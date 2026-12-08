"""Evaluate TGSMNet with the paper's temporal-window inference protocol."""

import argparse
import importlib
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage import measure
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.experiment_config import (
    build_teacher_dataset,
    dataset_names,
    get_dataset_spec,
    resolve_data_dir,
    resolve_weight_path,
)
from utils.metrics_mirst import AlignedMetricTracker


def clean_state_dict(state_dict):
    return {k.replace("module.", ""): v for k, v in state_dict.items()}


def build_model(args):
    module = importlib.import_module(args.model_module)
    model_cls = getattr(module, args.model_class)
    return model_cls(
        in_channels=1,
        num_classes=1,
        base_c=args.base_channel,
        n_frames=args.time_steps,
        seg_num=args.seg_num,
    )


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


def pad_to_multiple(images, masks, multiple):
    if multiple <= 1:
        return images, masks

    h, w = images.shape[-2:]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return images, masks

    padding = (0, pad_w, 0, pad_h)
    images = F.pad(images, padding, mode="constant", value=0.0)
    masks = F.pad(masks, padding, mode="constant", value=0.0)
    return images, masks


class TeacherInference:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.results = None

        print(f"=> Loading model: {args.model_module}.{args.model_class}")
        self.model = build_model(args).to(self.device)

        print(f"=> Loading weights from {args.weights}")
        checkpoint = torch.load(args.weights, map_location=self.device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(
            clean_state_dict(state_dict),
            strict=not args.allow_partial_load,
        )
        self.model.eval()

        print(f"=> Loading {args.dataset} sequence dataset")
        dataset_spec = get_dataset_spec(args.dataset)
        self.dataset = build_teacher_dataset(
            dataset_spec,
            root_dir=args.data_dir,
            mode=args.dataset_mode,
            time_steps=args.time_steps,
            crop_size=args.crop_size,
            stride=args.stride,
            sample_rate=dataset_spec.inference_sample_rate,
        )
        self.loader = DataLoader(
            self.dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=torch.cuda.is_available(),
        )

        self.tracker = AlignedMetricTracker(threshold_eval=args.threshold)
        os.makedirs(args.save_dir, exist_ok=True)

    def sample_meta(self, sample_idx):
        sample = self.dataset.samples[sample_idx]
        scene = sample["scene"]
        frame_name = sample["frames"][0]
        scene_img_dir = sample.get("scene_img_dir")
        if scene_img_dir is None:
            scene_img_dir = os.path.join(self.dataset.images_dir, scene)
        img_path = os.path.join(scene_img_dir, frame_name)
        with Image.open(img_path) as img:
            width, height = img.size
        return int(height), int(width), str(scene)

    def resolve_batch_meta(self, batch_idx, batch_pos, original_size=None, seq_names=None):
        if original_size is not None:
            try:
                if torch.is_tensor(original_size):
                    vals = original_size[batch_pos].detach().cpu().tolist()
                else:
                    vals = original_size[batch_pos]
                orig_h, orig_w = int(vals[0]), int(vals[1])
            except Exception:
                orig_h, orig_w, _scene = self.sample_meta(batch_idx * self.args.batch_size + batch_pos)
        else:
            orig_h, orig_w, _scene = self.sample_meta(batch_idx * self.args.batch_size + batch_pos)

        if seq_names is not None:
            if isinstance(seq_names, (list, tuple)):
                seq_name = str(seq_names[batch_pos])
            else:
                seq_name = str(seq_names)
        else:
            _h, _w, seq_name = self.sample_meta(batch_idx * self.args.batch_size + batch_pos)

        return orig_h, orig_w, seq_name

    def unpack_batch(self, batch):
        if len(batch) == 2:
            images, masks = batch
            return images, masks, None, None
        if len(batch) >= 4:
            images, masks, original_size, seq_names = batch[:4]
            return images, masks, original_size, seq_names
        raise ValueError(f"Unsupported batch format with length {len(batch)}")

    def run(self):
        print(f"=> Starting teacher inference on {self.args.dataset} sequence windows")
        total_inference_time = 0.0
        total_frames_processed = 0

        with torch.inference_mode():
            for batch_idx, batch in enumerate(tqdm(self.loader)):
                images, masks, original_size, seq_names = self.unpack_batch(batch)
                images = images.to(self.device, non_blocking=True).float()
                masks = masks.to(self.device, non_blocking=True).float()

                images, masks = pad_to_multiple(images, masks, self.args.align_size)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start_time = time.time()

                outputs = self.model(images)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                end_time = time.time()

                total_inference_time += end_time - start_time
                total_frames_processed += images.shape[0] * images.shape[1]

                probs = torch.sigmoid(outputs)
                batch_size = probs.shape[0]
                for b in range(batch_size):
                    sample_idx = batch_idx * self.args.batch_size + b
                    if sample_idx >= len(self.dataset.samples):
                        continue

                    orig_h, orig_w, seq_name = self.resolve_batch_meta(
                        batch_idx,
                        b,
                        original_size=original_size,
                        seq_names=seq_names,
                    )
                    valid_h = min(orig_h, probs.shape[-2])
                    valid_w = min(orig_w, probs.shape[-1])

                    probs_valid = probs[b, :, 0, :valid_h, :valid_w]
                    masks_valid = masks[b, :, 0, :valid_h, :valid_w]
                    centroids_valid = extract_centroids_from_mask(masks_valid)

                    self.tracker.update(
                        pred_probs=probs_valid,
                        targets=masks_valid,
                        centroids=centroids_valid,
                        seq_name=seq_name,
                    )

        fps = total_frames_processed / total_inference_time if total_inference_time > 0 else 0.0
        print("\n=> Inference finished")
        print(f"   Total frames: {total_frames_processed}")
        print(f"   Total time  : {total_inference_time:.4f}s")
        print(f"   FPS         : {fps:.2f}")

        self.results = self.tracker.get_results()
        self.print_and_save_metrics(self.results, fps)

    def print_and_save_metrics(self, results, fps):
        miou_val = results.get("mIoU", 0.0)
        auc_total = results.get("AUC_Total", 0.0)
        auc_low = results.get("AUC_LowSNR", -1.0)
        auc_high = results.get("AUC_HighSNR", -1.0)
        pd = results.get("Pd", 0.0)
        fa = results.get("Fa", 0.0)
        detail_text = results.get("Detailed_Text", "")

        print("=" * 50)
        print(f"  Teacher {self.args.dataset.upper()} Evaluation Results")
        print("=" * 50)
        print(f"  mIoU         : {miou_val:.4f}")
        print(f"  Pd (Recall)  : {pd:.4f} @ th={self.args.threshold}")
        print(f"  Fa (Rate)    : {fa:.2e} @ th={self.args.threshold}")
        print("-" * 50)
        print(f"  AUC (Total)  : {auc_total:.4f}")
        if auc_low >= 0:
            print(f"  AUC (Low SNR): {auc_low:.4f}")
        if auc_high >= 0:
            print(f"  AUC (High SNR): {auc_high:.4f}")
        print("-" * 50)
        print(f"  FPS          : {fps:.2f}")
        print("=" * 50)

        metrics_path = os.path.join(self.args.save_dir, "metrics.txt")
        with open(metrics_path, "w") as f:
            f.write(detail_text + "\n")
            f.write("-" * 30 + "\n")
            f.write(f"mIoU: {miou_val:.6f}\n")
            f.write(f"Pd: {pd:.6f}\n")
            f.write(f"Fa: {fa:.2e}\n")
            f.write(f"AUC_Total: {auc_total:.6f}\n")
            f.write(f"AUC_LowSNR: {auc_low:.6f}\n")
            f.write(f"AUC_HighSNR: {auc_high:.6f}\n")
            f.write(f"FPS: {fps:.2f}\n")
        print(f"=> Metrics saved to {metrics_path}")

        thresholds = results.get("thresholds")
        pd_curve = results.get("Pd_curve")
        fa_curve = results.get("Fa_curve")
        if thresholds and pd_curve and fa_curve:
            self.save_threshold_curves(thresholds, pd_curve, fa_curve, fps, results)

    def save_threshold_curves(self, thresholds, pd_curve, fa_curve, fps, results):
        csv_path = os.path.join(self.args.save_dir, "threshold_curve.csv")
        with open(csv_path, "w") as f:
            f.write("threshold,Pd,Fa\n")
            for th, pd, fa in zip(thresholds, pd_curve, fa_curve):
                f.write(f"{th:.8f},{pd:.6f},{fa:.2e}\n")

        npz_path = os.path.join(self.args.save_dir, "threshold_curve.npz")
        np.savez(
            npz_path,
            thresholds=np.array(thresholds),
            Pd=np.array(pd_curve),
            Fa=np.array(fa_curve),
            fps=fps,
            AUC_Total=np.array([results.get("AUC_Total", 0.0)]),
            mIoU=np.array([results.get("mIoU", 0.0)]),
        )
        print(f"=> Threshold curves saved to {csv_path} and {npz_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run TGSMNet teacher inference.")
    parser.add_argument("--dataset", type=str, default="leo", choices=dataset_names())
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default=None)

    parser.add_argument("--model_module", type=str, default="model.TGSMNet")
    parser.add_argument("--model_class", type=str, default="DST_MambaNet_Lite")
    parser.add_argument("--allow_partial_load", action="store_true")

    parser.add_argument("--dataset_mode", type=str, default="test")
    parser.add_argument("--time_steps", type=int, default=24)
    parser.add_argument("--seg_num", type=int, default=None)
    parser.add_argument("--crop_size", type=int, default=None)
    parser.add_argument("--base_channel", type=int, default=16)
    parser.add_argument("--stride", type=int, default=24)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--align_size",
        type=int,
        default=None,
        help="Spatial padding alignment multiple at inference (defaults: 32 for leo/mirsdt, 8 for tsirmt).",
    )
    parser.add_argument("--threshold", type=float, default=0.5)

    args = parser.parse_args()
    spec = get_dataset_spec(args.dataset)
    args.data_dir = resolve_data_dir(spec, args.data_dir, args.data_root)
    args.weights = resolve_weight_path(spec, "teacher", args.weights)
    args.save_dir = args.save_dir or str(
        Path(__file__).resolve().parent / "outputs" / spec.name / "teacher_evaluation"
    )
    args.seg_num = spec.seg_num if args.seg_num is None else args.seg_num
    args.crop_size = spec.eval_crop_size if args.crop_size is None else args.crop_size
    args.align_size = spec.teacher_align_size if args.align_size is None else args.align_size
    runner = TeacherInference(args)
    runner.run()
