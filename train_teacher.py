"""Train TGSMNet, the paper's temporal-window teacher."""

import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import argparse
import csv
import gc
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
from skimage import measure
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from model.TGSMNet import DST_MambaNet_Lite
from utils.experiment_config import (
    apply_training_defaults,
    build_teacher_dataset,
    dataset_names,
    get_dataset_spec,
)
from utils.losses import CombinedLoss
from utils.metrics_mirst import AlignedMetricTracker


def setup_distributed():
    if "LOCAL_RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        return local_rank, True
    print("Warning: Not using DDP. Single GPU mode.")
    return 0, False


def set_seed(rank):
    seed = 42 + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def worker_init_fn(_worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def clean_state_dict(state_dict):
    return {k.replace("module.", ""): v for k, v in state_dict.items()}


def build_dataset(args, mode):
    spec = get_dataset_spec(args.dataset)
    return build_teacher_dataset(
        spec,
        root_dir=args.data_dir,
        mode=mode,
        time_steps=args.time_steps,
        crop_size=args.crop_size,
        sample_rate=(
            args.sample_rate if mode == "train" else spec.inference_sample_rate
        ),
        stride=1 if mode == "train" else args.val_stride,
    )


def unpack_batch(batch):
    if not isinstance(batch, (list, tuple)) or len(batch) < 2:
        raise ValueError("Expected batch tuple/list with at least images and masks")
    images = batch[0]
    masks = batch[1]
    original_size = batch[2] if len(batch) > 2 else None
    seq_names = batch[3] if len(batch) > 3 else None
    return images, masks, original_size, seq_names


def extract_centroids_from_mask(mask_tensor):
    if torch.is_tensor(mask_tensor):
        mask_np = mask_tensor.detach().cpu().numpy()
        out_device = mask_tensor.device
    else:
        mask_np = mask_tensor
        out_device = "cpu"

    need_squeeze = False
    if mask_np.ndim == 2:
        mask_np = mask_np[np.newaxis, ...]
        need_squeeze = True

    centroid_np = np.zeros_like(mask_np)
    for t in range(mask_np.shape[0]):
        label_im = measure.label(mask_np[t], connectivity=2)
        props = measure.regionprops(label_im)
        h, w = mask_np.shape[1], mask_np.shape[2]
        for prop in props:
            cy, cx = prop.centroid
            cy, cx = int(round(cy)), int(round(cx))
            if 0 <= cy < h and 0 <= cx < w:
                centroid_np[t, cy, cx] = 1

    if need_squeeze:
        centroid_np = centroid_np[0]

    return torch.from_numpy(centroid_np).to(out_device)


def val_seq_name(val_loader, sample_idx, seq_names=None, batch_pos=0):
    if seq_names is not None:
        if isinstance(seq_names, (list, tuple)):
            return str(seq_names[batch_pos])
        return str(seq_names)

    dataset = getattr(val_loader, "dataset", None)
    samples = getattr(dataset, "samples", None)
    if samples is None or sample_idx >= len(samples):
        return f"seq_{sample_idx}"
    return str(samples[sample_idx].get("scene", f"seq_{sample_idx}"))


def valid_hw(original_size, batch_pos, h, w):
    if original_size is None:
        return h, w

    try:
        if torch.is_tensor(original_size):
            vals = original_size[batch_pos].detach().cpu().tolist()
        elif isinstance(original_size, (list, tuple)):
            vals = original_size[batch_pos]
        else:
            return h, w
        orig_h, orig_w = int(vals[0]), int(vals[1])
        return min(orig_h, h), min(orig_w, w)
    except Exception:
        return h, w


def validate(model, val_loader, device, criterion, threshold_eval=0.5):
    model.eval()
    tracker = AlignedMetricTracker(threshold_eval=threshold_eval)
    val_loss = 0.0
    valid_batches = 0

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    with torch.no_grad():
        batch_size = getattr(val_loader, "batch_size", 1) or 1
        for batch_idx, batch in enumerate(val_loader):
            images, masks, original_size, seq_names = unpack_batch(batch)
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with autocast():
                outputs = model(images)
                out_flat = outputs.reshape(-1, 1, outputs.size(-2), outputs.size(-1))
                mask_flat = masks.reshape(-1, 1, masks.size(-2), masks.size(-1))
                loss = criterion(out_flat, mask_flat)

            if not torch.isnan(loss) and not torch.isinf(loss):
                val_loss += loss.item()
                valid_batches += 1

            probs = torch.sigmoid(outputs).detach().cpu()
            masks_cpu = masks.detach().cpu()
            current_bs = probs.shape[0]
            for b in range(current_bs):
                sample_idx = batch_idx * batch_size + b
                seq_name = val_seq_name(val_loader, sample_idx, seq_names, b)
                h, w = probs.shape[-2:]
                vh, vw = valid_hw(original_size, b, h, w)
                prob_seq = probs[b, :, 0, :vh, :vw]
                mask_seq = masks_cpu[b, :, 0, :vh, :vw]
                centroids = extract_centroids_from_mask(mask_seq)
                tracker.update(
                    pred_probs=prob_seq,
                    targets=mask_seq,
                    centroids=centroids,
                    seq_name=seq_name,
                )

    avg_loss = val_loss / max(valid_batches, 1)
    return avg_loss, tracker.get_results()


def main(args):
    local_rank, is_distributed = setup_distributed()
    set_seed(local_rank)
    device = torch.device("cuda", local_rank)

    train_dataset = build_dataset(args, mode="train")
    train_sampler = DistributedSampler(train_dataset) if is_distributed else None
    train_loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": (train_sampler is None),
        "sampler": train_sampler,
        "num_workers": args.workers,
        "pin_memory": True,
        "drop_last": True,
        "persistent_workers": args.workers > 0,
        "worker_init_fn": worker_init_fn,
    }
    if args.workers > 0:
        train_loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(train_dataset, **train_loader_kwargs)

    val_loader = None
    if local_rank == 0:
        val_dataset = build_dataset(args, mode="val")
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=max(1, args.workers // 2),
            pin_memory=True,
            persistent_workers=args.workers > 1,
        )

    model = DST_MambaNet_Lite(
        in_channels=1,
        num_classes=1,
        base_c=args.base_channel,
        n_frames=args.time_steps,
        seg_num=args.seg_num,
    ).to(device)

    if is_distributed:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.scheduler == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )
    else:
        milestones = list(range(5, args.epochs + 1, 5))
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.5)

    criterion = CombinedLoss().to(device)
    scaler = GradScaler()

    if local_rank == 0:
        print("--- Teacher Training With Aligned MIRST Metrics ---")
        print(f"Dataset: {args.dataset}")
        print(f"Model: DST_MambaNet_Lite | BaseC={args.base_channel}")
        print(f"Metrics: utils.metrics_mirst.AlignedMetricTracker @ th={args.metric_threshold}")

    start_epoch = 0
    best_miou = 0.0
    best_pd = 0.0
    best_fa = 1.0
    best_auc = 0.0

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model_state = ckpt.get("model_state_dict", ckpt)
        unwrap_model(model).load_state_dict(clean_state_dict(model_state), strict=True)
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception:
                pass
        if "scaler_state_dict" in ckpt:
            try:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            except Exception:
                pass
        if "epoch" in ckpt and "last.pth" in args.resume:
            start_epoch = ckpt["epoch"] + 1
        best_miou = ckpt.get("best_miou", ckpt.get("best_iou", 0.0))
        best_pd = ckpt.get("best_pd", 0.0)
        best_fa = ckpt.get("best_fa", 1.0)
        best_auc = ckpt.get("best_auc", 0.0)

    csv_path = os.path.join(args.save_dir, "train_val_metrics_aligned.csv")
    csv_fields = [
        "epoch",
        "train_loss",
        "val_loss",
        "miou",
        "pd",
        "fa",
        "auc_total",
        "auc_low_snr",
        "auc_high_snr",
        "lr",
        "time_sec",
    ]
    if local_rank == 0 and not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=csv_fields).writeheader()

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, args.epochs):
        if is_distributed:
            train_sampler.set_epoch(epoch)

        model.train()
        epoch_loss = 0.0
        valid_batches = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}") if local_rank == 0 else train_loader

        for i, batch in enumerate(pbar):
            images, masks, _original_size, _seq_names = unpack_batch(batch)
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with autocast():
                outputs = model(images)
                out_flat = outputs.reshape(-1, 1, outputs.size(-2), outputs.size(-1))
                mask_flat = masks.reshape(-1, 1, masks.size(-2), masks.size(-1))
                loss = criterion(out_flat, mask_flat)
                loss = loss / args.accumulation_steps

            if torch.isnan(loss) or torch.isinf(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()

            if (i + 1) % args.accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            loss_val = loss.item() * args.accumulation_steps
            epoch_loss += loss_val
            valid_batches += 1

            if local_rank == 0:
                pbar.set_postfix(
                    {
                        "loss": f"{loss_val:.4f}",
                        "lr": f"{optimizer.param_groups[0]['lr']:.3e}",
                    }
                )

        scheduler.step()
        gc.collect()
        torch.cuda.empty_cache()

        if local_rank == 0:
            avg_train_loss = epoch_loss / max(valid_batches, 1)
            val_model = unwrap_model(model)
            val_loss, metrics = validate(
                val_model,
                val_loader,
                device,
                criterion,
                threshold_eval=args.metric_threshold,
            )

            curr_miou = metrics["mIoU"]
            curr_pd = metrics["Pd"]
            curr_fa = metrics["Fa"]
            curr_auc = metrics["AUC_Total"]
            curr_auc_low = metrics["AUC_LowSNR"]
            curr_auc_high = metrics["AUC_HighSNR"]

            row = {
                "epoch": epoch + 1,
                "train_loss": float(avg_train_loss),
                "val_loss": float(val_loss),
                "miou": float(curr_miou),
                "pd": float(curr_pd),
                "fa": float(curr_fa),
                "auc_total": float(curr_auc),
                "auc_low_snr": float(curr_auc_low),
                "auc_high_snr": float(curr_auc_high),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "time_sec": float(time.time()),
            }
            with open(csv_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=csv_fields).writerow(row)

            print(f"Epoch {epoch + 1}: TrainLoss={avg_train_loss:.4f}, ValLoss={val_loss:.4f}")
            print(
                f" >> [Aligned Metrics @ th={args.metric_threshold}] "
                f"mIoU: {curr_miou:.4f} | Pd: {curr_pd:.4f} | "
                f"Fa: {curr_fa:.2e} | AUC_Total: {curr_auc:.4f} | "
                f"AUC_Low: {curr_auc_low:.4f} | AUC_High: {curr_auc_high:.4f}"
            )

            save_dict = {
                "epoch": epoch,
                "model_state_dict": val_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_miou": best_miou,
                "best_iou": best_miou,
                "best_pd": best_pd,
                "best_fa": best_fa,
                "best_auc": best_auc,
            }
            torch.save(save_dict, os.path.join(args.save_dir, "last.pth"))

            if curr_miou > best_miou:
                best_miou = curr_miou
                save_dict["best_miou"] = best_miou
                save_dict["best_iou"] = best_miou
                torch.save(save_dict, os.path.join(args.save_dir, "best_miou.pth"))
                torch.save(save_dict, os.path.join(args.save_dir, "best_iou.pth"))
                print(" >>> New Best mIoU! Saved.")
            if curr_pd > best_pd:
                best_pd = curr_pd
                save_dict["best_pd"] = best_pd
                torch.save(save_dict, os.path.join(args.save_dir, "best_pd.pth"))
                print(" >>> New Best Pd! Saved.")
            if curr_fa < best_fa:
                best_fa = curr_fa
                save_dict["best_fa"] = best_fa
                torch.save(save_dict, os.path.join(args.save_dir, "best_fa.pth"))
                print(" >>> New Best Fa! Saved.")
            if curr_auc > best_auc:
                best_auc = curr_auc
                save_dict["best_auc"] = best_auc
                torch.save(save_dict, os.path.join(args.save_dir, "best_auc.pth"))
                print(" >>> New Best AUC! Saved.")

    if is_distributed:
        dist.destroy_process_group()


def dist_worker(rank, args):
    world_size = torch.cuda.device_count()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = args.master_port
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the TGSMNet teacher.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="leo",
        choices=dataset_names(),
    )
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default="")

    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--sample_rate", type=int, default=None)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--time_steps", type=int, default=24)
    parser.add_argument("--seg_num", type=int, default=None)
    parser.add_argument("--crop_size", type=int, default=None)
    parser.add_argument("--base_channel", type=int, default=16)
    parser.add_argument("--val_stride", type=int, default=24)
    parser.add_argument("--metric_threshold", type=float, default=0.5)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["multistep", "cosine"])
    parser.add_argument("--master_port", type=str, default="29511")

    args = apply_training_defaults(parser.parse_args(), role="teacher")
    os.makedirs(args.save_dir, exist_ok=True)

    if "LOCAL_RANK" in os.environ:
        main(args)
    else:
        world_size = min(args.world_size, torch.cuda.device_count())
        if world_size > 1:
            mp.spawn(dist_worker, nprocs=world_size, args=(args,))
        else:
            main(args)
