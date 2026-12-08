"""Train TGSMNet-S with the paper's ATMD teacher-student objective.

TGSMNet is frozen and supplies S4/S8 scale-shift coefficients and predictions;
TGSMNet-S supplies the corresponding coefficients while learning from ATMD.
"""

import os
# Limit CUDA allocation splitting during training.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import importlib
import random
import argparse
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import autocast, GradScaler
import torch.multiprocessing as mp
import gc
import numpy as np
import csv

# Models and training utilities.
from model.TGSMNet import DST_MambaNet_Lite

# The paper-facing filename contains a hyphen, so it is loaded dynamically.
Student_Dual_Mamba = importlib.import_module("model.TGSMNet-S").Student_Dual_Mamba
from utils.losses import CombinedLoss
from utils.distill_loss_v1 import ConditionalCorrectionLoss
from utils.experiment_config import (
    apply_training_defaults,
    build_teacher_dataset,
    dataset_names,
    get_dataset_spec,
)
from train_teacher import validate as validate_aligned

# ATMD coefficient-alignment helpers.

class FeatureAdaptor(nn.Module):
    """Align student coefficient channels with teacher coefficients if needed."""

    def __init__(self, s_channels, t_channels):
        super().__init__()
        if s_channels == t_channels:
            self.conv = nn.Identity()
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(s_channels, t_channels, 1, bias=False),
                nn.BatchNorm2d(t_channels),
                nn.LeakyReLU(negative_slope=0.1, inplace=True)
            )
    
    def forward(self, x):
        return self.conv(x)

teacher_features = {}
def get_modulator_output(name):
    """Capture TGSMNet Q_t = [alpha_t; beta_t] for ATMD supervision."""
    def hook(model, input, output):
        teacher_features[name] = output
    return hook

def unwrap_model(model):
    if hasattr(model, 'module'):
        return model.module
    return model

# Distributed training and reproducibility setup.

def setup_distributed():
    if "LOCAL_RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', init_method='env://')
        return local_rank, True
    else:
        print("Warning: Not using DDP. Single GPU mode.")
        return 0, False

def set_seed(seed, rank):
    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def worker_init_fn(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def validate(model, val_loader, device, criterion):
    return validate_aligned(model, val_loader, device, criterion)

# TGSMNet-S training with the frozen TGSMNet teacher.

def main(args):
    local_rank, is_distributed = setup_distributed()
    set_seed(args.seed, local_rank)
    device = torch.device("cuda", local_rank)
    os.makedirs(args.save_dir, exist_ok=True)

    if local_rank == 0:
        run_config = {
            "arguments": vars(args),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
        }
        with open(os.path.join(args.save_dir, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(run_config, f, indent=2, sort_keys=True, default=str)

    # The teacher and student receive the same temporally aligned clips.
    dataset_spec = get_dataset_spec(args.dataset)
    train_dataset = build_teacher_dataset(
        dataset_spec,
        root_dir=args.data_dir,
        mode='train',
        time_steps=args.time_steps,
        crop_size=args.crop_size,
        sample_rate=args.sample_rate,
    )
    train_sampler = DistributedSampler(train_dataset) if is_distributed else None
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, 
        shuffle=(train_sampler is None), sampler=train_sampler,
        num_workers=args.workers, pin_memory=True, drop_last=True,
        persistent_workers=args.workers > 0,
        worker_init_fn=worker_init_fn,
        generator=torch.Generator().manual_seed(args.seed + local_rank),
    )

    val_loader = None
    if local_rank == 0:
        val_dataset = build_teacher_dataset(
            dataset_spec,
            root_dir=args.data_dir,
            mode='val',
            time_steps=args.time_steps,
            crop_size=args.crop_size,
            sample_rate=dataset_spec.inference_sample_rate,
            stride=args.time_steps,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.val_workers,
            pin_memory=True,
            persistent_workers=args.val_workers > 0,
        )

    # Frozen TGSMNet temporal-window teacher.
    teacher = None
    if not args.no_kd:
        if local_rank == 0: print(f"loading Teacher from {args.teacher_ckpt}...")
        teacher = DST_MambaNet_Lite(
            in_channels=1, num_classes=1, base_c=args.teacher_base_c,
            n_frames=args.time_steps, seg_num=args.seg_num
        ).to(device)

        ckpt = torch.load(args.teacher_ckpt, map_location=device)
        teacher.load_state_dict(ckpt['model_state_dict'])
        teacher.eval()
        for p in teacher.parameters(): p.requires_grad = False

        # The frozen teacher runs in FP16 to reduce training memory.
        teacher.half()

        # Capture Q_t^(4) and Q_t^(8) from the teacher's TSFiLM projections.
        teacher.st_block2.time_modulator.register_forward_hook(get_modulator_output('mod_s4'))
        teacher.bottleneck_mamba.time_modulator.register_forward_hook(get_modulator_output('mod_s8'))

    # TGSMNet-S streaming student, evaluated causally during deployment.
    if local_rank == 0: print(f"Initializing Student_Dual_Mamba...")
    student = Student_Dual_Mamba(
        in_channels=1, num_classes=1, base_c=args.student_base_c
    ).to(device)

    # --- Adaptors ---
    t_dim_s4 = args.teacher_base_c * 4 * 2
    s_dim_s4 = args.student_base_c * 4 * 2
    adaptor_s4 = FeatureAdaptor(s_dim_s4, t_dim_s4).to(device)

    t_dim_s8 = args.teacher_base_c * 8 * 2
    s_dim_s8 = args.student_base_c * 8 * 2
    adaptor_s8 = FeatureAdaptor(s_dim_s8, t_dim_s8).to(device)

    # Optimize the student and any required coefficient adaptors.
    params = list(student.parameters()) + list(adaptor_s4.parameters()) + list(adaptor_s8.parameters())
    optimizer = optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    if local_rank == 0:
        print(f"--- ATMD Distillation Configuration ---")
        print(f"Dataset: {args.dataset}")
        print(f"Student BaseC: {args.student_base_c} | Teacher BaseC: {args.teacher_base_c}")
        print(f"Seed: {args.seed} | No-KD: {args.no_kd}")
        print(f"Prediction weights: beta_fg={args.beta_fg} | beta_bg={args.beta_bg} | gamma={args.gamma}")
        print(f"Modulation modes: foreground={args.mod_fg_mode} | background={args.mod_bg_mode}")
        print(f"Warm-up: {args.warmup_epochs} supervised epoch(s) before distillation")
        print(f"Tracking: mIoU, Pd, Fa, AUC")

    scaler = GradScaler()

    # Best-checkpoint metrics.
    best_miou = 0.0
    best_pd = 0.0
    best_fa = 1.0 
    best_auc = 0.0
    start_epoch = 0

    # CSV logging (only rank0)
    csv_path = os.path.join(args.save_dir, "train_val_metrics.csv")
    csv_fields = [
        "epoch", "mod_fg_mode", "mod_bg_mode", "train_loss",
        "train_mod_fg", "train_mod_bg",
        "s4_fg_active_ratio", "s4_bg_active_ratio",
        "s8_fg_active_ratio", "s8_bg_active_ratio",
        "val_loss", "pd", "fa", "miou",
        "auc", "lr", "time_sec"
    ]

    if local_rank == 0:
        if not os.path.exists(csv_path):
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=csv_fields)
                writer.writeheader()

    # Resume student and adaptor training states.
    if args.resume and os.path.exists(args.resume):
        if local_rank == 0: print(f"Resuming from {args.resume}...")
        checkpoint = torch.load(args.resume, map_location=device)
        
        student.load_state_dict(checkpoint['student_state_dict'])
        adaptor_s4.load_state_dict(checkpoint['adaptor_s4_state_dict'])
        adaptor_s8.load_state_dict(checkpoint['adaptor_s8_state_dict'])
        
        if 'optimizer_state_dict' in checkpoint: optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scaler_state_dict' in checkpoint: scaler.load_state_dict(checkpoint['scaler_state_dict'])
        if 'epoch' in checkpoint: start_epoch = checkpoint['epoch'] + 1
        
        best_miou = checkpoint.get('best_miou', 0.0)
        best_pd = checkpoint.get('best_pd', 0.0)
        best_fa = checkpoint.get('best_fa', 1.0)
        best_auc = checkpoint.get('best_auc', 0.0)

    # --- DDP ---
    if is_distributed:
        student = nn.SyncBatchNorm.convert_sync_batchnorm(student)
        student = DDP(student, device_ids=[local_rank], find_unused_parameters=False)
        
        if len(list(adaptor_s4.parameters())) > 0:
            adaptor_s4 = nn.SyncBatchNorm.convert_sync_batchnorm(adaptor_s4)
            adaptor_s4 = DDP(adaptor_s4, device_ids=[local_rank])
        
        if len(list(adaptor_s8.parameters())) > 0:
            adaptor_s8 = nn.SyncBatchNorm.convert_sync_batchnorm(adaptor_s8)
            adaptor_s8 = DDP(adaptor_s8, device_ids=[local_rank])

    # Paper ATMD objective and its fixed weighting coefficients.
    base_criterion = CombinedLoss().to(device)
    distill_criterion = ConditionalCorrectionLoss(
        base_criterion, 
        alpha=args.alpha,
        beta_fg=args.beta_fg,
        beta_bg=args.beta_bg,
        gamma=args.gamma,
        mask_downsample=args.distill_mask_downsample,
        mod_fg_mode=args.mod_fg_mode,
        mod_bg_mode=args.mod_bg_mode,
    ).to(device)


    # Student training loop.
    for epoch in range(start_epoch, args.epochs):
        if is_distributed: train_sampler.set_epoch(epoch)
        
        student.train()
        adaptor_s4.train()
        adaptor_s8.train()
        
        epoch_stats = {
            'loss': 0.0, 'gt': 0.0, 'soft': 0.0, 'mod': 0.0,
            'mod_fg': 0.0, 'mod_bg': 0.0,
            's4_fg_active_ratio': 0.0, 's4_bg_active_ratio': 0.0,
            's8_fg_active_ratio': 0.0, 's8_bg_active_ratio': 0.0,
        }
        valid_batches = 0

        pbar = tqdm(train_loader, desc=f"Ep {epoch+1}/{args.epochs}") if local_rank == 0 else train_loader

        warmup_active = epoch < args.warmup_epochs
        distillation_active = not args.no_kd and not warmup_active

        for i, (images, masks) in enumerate(pbar):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast():
                # Warm-up trains only the student with the supervised objective.
                # The teacher and adapters are first used after this phase.
                if not distillation_active:
                    s_out = student(images)
                    s_out_flat = s_out.view(-1, 1, args.crop_size, args.crop_size)
                    mask_flat = masks.view(-1, 1, args.crop_size, args.crop_size)
                    loss = base_criterion(s_out_flat, mask_flat)
                    l_gt = loss
                    l_soft = loss.new_zeros(())
                    l_mod = loss.new_zeros(())
                    mod_stats = {
                        f'{stage}_{name}': loss.new_zeros(())
                        for stage in ('s4', 's8')
                        for name in (
                            'fg_loss', 'bg_loss',
                            'fg_active_ratio', 'bg_active_ratio',
                        )
                    }
                else:
                    # Teacher (NoGrad)
                    with torch.no_grad():
                        t_out = teacher(images)
                        t_mod_s4_raw = teacher_features['mod_s4']
                        t_mod_s8_raw = teacher_features['mod_s8']

                    # Student (Grad)
                    s_out, s_mods_raw = student(images, return_feats=True)
                    s_mod_s4_raw, s_mod_s8_raw = s_mods_raw

                    # Flatten & Adapt
                    B, T = images.shape[:2]
                    def process_mod(raw, adaptor):
                        flat = raw.view(B*T, -1, raw.size(-2), raw.size(-1))
                        return adaptor(flat)

                    t_mod_s4_flat = t_mod_s4_raw.view(B*T, -1, t_mod_s4_raw.size(-2), t_mod_s4_raw.size(-1))
                    s_mod_s4_adapted = process_mod(s_mod_s4_raw, adaptor_s4)

                    t_mod_s8_flat = t_mod_s8_raw.view(B*T, -1, t_mod_s8_raw.size(-2), t_mod_s8_raw.size(-1))
                    s_mod_s8_adapted = process_mod(s_mod_s8_raw, adaptor_s8)

                    # Loss Calculation
                    s_out_flat = s_out.view(-1, 1, args.crop_size, args.crop_size)
                    t_out_flat = t_out.view(-1, 1, args.crop_size, args.crop_size)
                    mask_flat = masks.view(-1, 1, args.crop_size, args.crop_size)

                    loss, l_gt, l_soft, l_mod = distill_criterion(
                        s_logits=s_out_flat, t_logits=t_out_flat, targets=mask_flat,
                        s_mods=[s_mod_s4_adapted, s_mod_s8_adapted],
                        t_mods=[t_mod_s4_flat, t_mod_s8_flat]
                    )
                    mod_stats = distill_criterion.last_mod_stats

            if torch.isnan(loss) or torch.isinf(loss): continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            # Accumulate ATMD component statistics.
            epoch_stats['loss'] += loss.item()
            epoch_stats['gt'] += l_gt.item()
            epoch_stats['soft'] += l_soft.item()
            epoch_stats['mod'] += l_mod.item()
            epoch_stats['mod_fg'] += sum(
                mod_stats[f'{stage}_fg_loss'].item()
                for stage in ('s4', 's8')
            )
            epoch_stats['mod_bg'] += sum(
                mod_stats[f'{stage}_bg_loss'].item()
                for stage in ('s4', 's8')
            )
            for name in (
                's4_fg_active_ratio', 's4_bg_active_ratio',
                's8_fg_active_ratio', 's8_bg_active_ratio',
            ):
                epoch_stats[name] += mod_stats[name].item()
            valid_batches += 1

            # Display weighted objective components.
            if local_rank == 0 and i % 5 == 0:
                # Student ground-truth contribution.
                w_gt = distill_criterion.alpha * l_gt.item()
                
                # Prediction contribution already includes its outer weights.
                w_soft = l_soft.item() 
                
                # Apply gamma to report the modulation contribution to total loss.
                w_mod = distill_criterion.gamma * l_mod.item()
                
                pbar.set_postfix_str(
                    f"Tot:{loss.item():.3f}|"
                    f"G:{w_gt:.3f}|S:{w_soft:.3f}|M:{w_mod:.3f}"
                )

        scheduler.step()
        gc.collect()
        torch.cuda.empty_cache()

        # Validation and checkpointing.
        if local_rank == 0:
            avg_train_loss = epoch_stats['loss'] / max(valid_batches, 1)
            
            val_model = unwrap_model(student)
            val_loss, metrics = validate(val_model, val_loader, device, base_criterion)
            
            # Extract validation metrics.
            curr_miou = metrics['mIoU']
            curr_pd = metrics['Pd']
            curr_fa = metrics['Fa']
            curr_auc = metrics['AUC_Total']

            # Append the training and validation record.
            row = {
                "epoch": epoch + 1,
                "mod_fg_mode": args.mod_fg_mode,
                "mod_bg_mode": args.mod_bg_mode,
                "train_loss": float(avg_train_loss),
                "train_mod_fg": float(epoch_stats['mod_fg'] / max(valid_batches, 1)),
                "train_mod_bg": float(epoch_stats['mod_bg'] / max(valid_batches, 1)),
                "s4_fg_active_ratio": float(epoch_stats['s4_fg_active_ratio'] / max(valid_batches, 1)),
                "s4_bg_active_ratio": float(epoch_stats['s4_bg_active_ratio'] / max(valid_batches, 1)),
                "s8_fg_active_ratio": float(epoch_stats['s8_fg_active_ratio'] / max(valid_batches, 1)),
                "s8_bg_active_ratio": float(epoch_stats['s8_bg_active_ratio'] / max(valid_batches, 1)),
                "val_loss": float(val_loss),
                "pd": float(curr_pd),
                "fa": float(curr_fa),
                "miou": float(curr_miou),
                "auc": float(curr_auc),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "time_sec": float(time.time())
            }

            with open(csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=csv_fields)
                writer.writerow(row)

            print(f"Epoch {epoch+1}: TrainLoss={avg_train_loss:.4f}, ValLoss={val_loss:.4f}")
            print(f" >> [Metrics] mIoU: {curr_miou:.4f} | Pd: {curr_pd:.4f} | Fa: {curr_fa:.2e} | AUC: {curr_auc:.4f}")

            save_dict = {
                'epoch': epoch,
                'seed': args.seed,
                'no_kd': args.no_kd,
                'alpha': args.alpha,
                'beta_fg': args.beta_fg,
                'beta_bg': args.beta_bg,
                'gamma': args.gamma,
                'distill_mask_downsample': args.distill_mask_downsample,
                'mod_fg_mode': args.mod_fg_mode,
                'mod_bg_mode': args.mod_bg_mode,
                'warmup_epochs': args.warmup_epochs,
                'distillation_active': distillation_active,
                'student_state_dict': unwrap_model(student).state_dict(),
                'adaptor_s4_state_dict': unwrap_model(adaptor_s4).state_dict(),
                'adaptor_s8_state_dict': unwrap_model(adaptor_s8).state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'best_miou': best_miou,
                'best_pd': best_pd, 'best_fa': best_fa,
                'best_auc': best_auc
            }
            
            # Save the latest and per-epoch checkpoints.
            torch.save(save_dict, os.path.join(args.save_dir, 'student_last.pth'))
            archive_name = f'student_epoch_{epoch+1}.pth'
            torch.save(save_dict, os.path.join(args.save_dir, archive_name))
            
            # Warm-up metrics are logged but are not eligible for the
            # distillation experiment's best-checkpoint selection.
            if not warmup_active and curr_miou > best_miou:
                best_miou = curr_miou
                save_dict['best_miou'] = best_miou
                torch.save(save_dict, os.path.join(args.save_dir, 'student_best_miou.pth'))
                print(f" >>> New Best mIoU! Saved.")

            if not warmup_active and curr_pd > best_pd:
                best_pd = curr_pd
                save_dict['best_pd'] = best_pd
                torch.save(save_dict, os.path.join(args.save_dir, 'student_best_pd.pth'))
                print(f" >>> New Best Pd! Saved.")

            if not warmup_active and curr_fa < best_fa:
                best_fa = curr_fa
                save_dict['best_fa'] = best_fa
                torch.save(save_dict, os.path.join(args.save_dir, 'student_best_fa.pth'))
                print(f" >>> New Best Fa! Saved.")

            if not warmup_active and curr_auc > best_auc:
                best_auc = curr_auc
                save_dict['best_auc'] = best_auc
                torch.save(save_dict, os.path.join(args.save_dir, 'student_best_auc.pth'))
                print(f" >>> New Best AUC! Saved.")

    if is_distributed: dist.destroy_process_group()

# DDP Launcher
def dist_worker(rank, args):
    world_size = torch.cuda.device_count()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29507"
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    main(args)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the TGSMNet-S student with ATMD distillation."
    )
    parser.add_argument('--dataset', type=str, default='leo', choices=dataset_names())
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--data_root', type=str, default=None)
    parser.add_argument('--teacher_ckpt', type=str, default=None)
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument('--resume', type=str, default='')
    
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--val_workers', type=int, default=2)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=42)
    
    parser.add_argument('--teacher_base_c', type=int, default=16)
    parser.add_argument('--student_base_c', type=int, default=16)
    
    parser.add_argument('--time_steps', type=int, default=24)
    parser.add_argument('--seg_num', type=int, default=None)
    parser.add_argument('--crop_size', type=int, default=None)
    parser.add_argument('--sample_rate', type=int, default=5)
    parser.add_argument('--scheduler', choices=['cosine'], default='cosine')
    parser.add_argument('--no_kd', action='store_true', help='Train the student with the ground-truth loss only.')
    parser.add_argument('--alpha', type=float, default=1.0, help='Ground-truth loss weight.')
    parser.add_argument('--beta_fg', type=float, default=0.0, help='Prediction-level foreground correction weight.')
    parser.add_argument('--beta_bg', type=float, default=2.0, help='Prediction-level background correction weight.')
    parser.add_argument('--gamma', type=float, default=1.0, help='S4/S8 modulation loss weight.')
    parser.add_argument(
        '--warmup_epochs', type=int, default=0,
        help='Number of initial supervised-only epochs before ATMD is enabled.',
    )
    parser.add_argument(
        '--distill_mask_downsample',
        choices=['nearest', 'max_pool'],
        default='nearest',
        help='Foreground-mask resizing used only by S4/S8 modulation distillation.',
    )
    parser.add_argument(
        '--mod_fg_mode',
        choices=['directional', 'symmetric', 'off'],
        default='directional',
        help='S4/S8 foreground modulation constraint. Full ATMD uses directional.',
    )
    parser.add_argument(
        '--mod_bg_mode',
        choices=['directional', 'symmetric', 'off'],
        default='directional',
        help='S4/S8 background modulation constraint. Full ATMD uses directional.',
    )
    
    args = apply_training_defaults(parser.parse_args(), role='student')
    os.makedirs(args.save_dir, exist_ok=True)
    
    if "LOCAL_RANK" in os.environ:
        main(args)
    else:
        world_size = torch.cuda.device_count()
        if world_size > 1:
            mp.spawn(dist_worker, nprocs=world_size, args=(args,))
        else:
            main(args)
