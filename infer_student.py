"""Run TGSMNet-S with frame-wise recurrent states as described in the paper."""

import argparse
import glob
import hashlib
import importlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from skimage import measure
from torch.utils.data import DataLoader
from tqdm import tqdm

# The paper-facing filename contains a hyphen, so it is loaded dynamically.
Student_Dual_Mamba = importlib.import_module("model.TGSMNet-S").Student_Dual_Mamba
from utils.experiment_config import (
    build_student_stream_dataset,
    dataset_names,
    get_dataset_spec,
    resolve_data_dir,
    resolve_weight_path,
)
from utils.metrics_mirst import AlignedMetricTracker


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


def clean_state_dict(state_dict):
    return {k.replace("module.", ""): v for k, v in state_dict.items()}


def resolve_original_size(original_size):
    if torch.is_tensor(original_size):
        vals = original_size[0].detach().cpu().tolist() if original_size.ndim >= 2 else original_size.detach().cpu().tolist()
    elif isinstance(original_size, (list, tuple)):
        vals = original_size[0]
        if torch.is_tensor(vals):
            vals = vals.detach().cpu().tolist()
    else:
        vals = original_size

    return int(vals[0]), int(vals[1])


def resolve_scene_name(scene_name):
    if isinstance(scene_name, (list, tuple)):
        scene_name = scene_name[0]
    if torch.is_tensor(scene_name):
        scene_name = scene_name.item() if scene_name.numel() == 1 else scene_name.detach().cpu().tolist()
    return str(scene_name)


def resolve_is_new_scene(is_new_scene):
    if torch.is_tensor(is_new_scene):
        return bool(is_new_scene.item())
    if isinstance(is_new_scene, (list, tuple)):
        return bool(is_new_scene[0])
    return bool(is_new_scene)


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return value


class StudentStreamInference:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tracker = AlignedMetricTracker(threshold_eval=args.threshold)
        self.loaded_checkpoint = {}
        self.loaded_weight_path = None
        self.loaded_weight_sha256 = None
        self.metrics_records = []

        print(f"=> Initializing STUDENT model (BaseC={args.student_base_c})...")
        self.model = Student_Dual_Mamba(
            in_channels=1,
            num_classes=1,
            base_c=args.student_base_c,
        ).to(self.device)

        print("=> Loading Streaming Dataset...")
        dataset_spec = get_dataset_spec(args.dataset)
        self.dataset = build_student_stream_dataset(
            dataset_spec,
            root_dir=args.data_dir,
            align_size=args.align_size,
        )

        self.loader = DataLoader(
            self.dataset,
            batch_size=1,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=torch.cuda.is_available(),
        )

        os.makedirs(args.save_dir, exist_ok=True)
        self.summary_path = os.path.join(args.save_dir, "stream_metrics_all_weights_2.txt")
        if os.path.exists(self.summary_path) and not args.append_metrics:
            os.remove(self.summary_path)
        self.metrics_json_path = os.path.join(args.save_dir, "metrics.json")
        if args.append_metrics and os.path.isfile(self.metrics_json_path):
            try:
                with open(self.metrics_json_path, "r", encoding="utf-8") as f:
                    previous = json.load(f)
                self.metrics_records = previous.get("runs", [])
            except (OSError, ValueError):
                self.metrics_records = []

    def load_weights(self, weight_path):
        print(f"=> Loading weights from {weight_path} ...")
        if not os.path.exists(weight_path):
            print(f"Error: Weights file not found: {weight_path}")
            return False

        try:
            checkpoint = torch.load(weight_path, map_location=self.device)
            state_dict = checkpoint.get("student_state_dict", checkpoint.get("model_state_dict", checkpoint))
            self.model.load_state_dict(clean_state_dict(state_dict), strict=not self.args.allow_partial_load)
            self.model.eval()
            self.loaded_checkpoint = checkpoint
            self.loaded_weight_path = os.path.abspath(weight_path)
            digest = hashlib.sha256()
            with open(weight_path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
            self.loaded_weight_sha256 = digest.hexdigest()
            return True
        except Exception as e:
            print(f"Error loading state_dict: {e}")
            return False

    def run_single_weight(self, weight_name):
        print(f"=> Starting streaming inference for: {weight_name}")
        total_time = 0.0
        total_frames = 0
        inference_params = {}
        self.tracker = AlignedMetricTracker(threshold_eval=self.args.threshold)

        with torch.inference_mode():
            for image, mask, original_size, scene_name, is_new_scene in tqdm(
                self.loader,
                desc=f"Infering {weight_name}",
            ):
                image = image.to(self.device, non_blocking=True).float()
                mask = mask.to(self.device, non_blocking=True).float()

                if resolve_is_new_scene(is_new_scene):
                    inference_params = {}

                curr_frame = image.unsqueeze(2)  # [B, 1, T=1, H, W]

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.time()

                out_frame, inference_params = self.model.step(
                    curr_frame,
                    inference_params,
                    decay_factor=self.args.decay_factor,
                )

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                total_time += time.time() - start
                total_frames += 1

                probs = torch.sigmoid(out_frame.squeeze(2))
                orig_h, orig_w = resolve_original_size(original_size)
                valid_h = min(orig_h, probs.shape[-2])
                valid_w = min(orig_w, probs.shape[-1])

                probs_valid = probs[0, 0, :valid_h, :valid_w]
                mask_valid = mask[0, 0, :valid_h, :valid_w]
                centroids_valid = extract_centroids_from_mask(mask_valid)

                self.tracker.update(
                    pred_probs=probs_valid,
                    targets=mask_valid,
                    centroids=centroids_valid,
                    seq_name=resolve_scene_name(scene_name),
                )

        fps = total_frames / total_time if total_time > 0 else 0.0
        results = self.tracker.get_results()
        output = {
            **results,
            "FPS": fps,
            "Total_Frames": total_frames,
        }
        self.print_and_save_metrics(output, fps, total_frames, weight_name)
        return output

    def print_and_save_metrics(self, results, fps, total_frames, weight_name):
        miou_val = results.get("mIoU", 0.0)
        auc_total = results.get("AUC_Total", 0.0)
        auc_low = results.get("AUC_LowSNR", -1.0)
        auc_high = results.get("AUC_HighSNR", -1.0)
        pd = results.get("Pd", 0.0)
        fa = results.get("Fa", 0.0)
        detail_text = results.get("Detailed_Text", "")

        print("\n" + "=" * 50)
        print(f"  STUDENT {self.args.dataset.upper()} REPORT FOR: {weight_name}")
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
        print(f"  Total frames : {total_frames}")
        print(f"  FPS          : {fps:.2f}")
        print("=" * 50 + "\n")

        with open(self.summary_path, "a") as f:
            f.write("==================================================\n")
            f.write(f"Weights File: {weight_name}\n")
            f.write(detail_text + "\n")
            f.write("-" * 30 + "\n")
            f.write(f"mIoU: {miou_val:.6f}\n")
            f.write(f"Pd: {pd:.6f}\n")
            f.write(f"Fa: {fa:.2e}\n")
            f.write(f"AUC_Total: {auc_total:.6f}\n")
            f.write(f"AUC_LowSNR: {auc_low:.6f}\n")
            f.write(f"AUC_HighSNR: {auc_high:.6f}\n")
            f.write(f"Total_Frames: {total_frames}\n")
            f.write(f"FPS: {fps:.2f}\n")
            f.write("==================================================\n\n")

        print(f"=> Metrics appended to {self.summary_path}")

        record = {
            "dataset": self.args.dataset,
            "weight_name": weight_name,
            "weight_path": self.loaded_weight_path,
            "weight_sha256": self.loaded_weight_sha256,
            "decay_factor": self.args.decay_factor,
            "threshold": self.args.threshold,
            "align_size": self.args.align_size,
            "student_base_c": self.args.student_base_c,
            "metrics": {
                key: results.get(key)
                for key in ("mIoU", "Pd", "Fa", "AUC_Total", "AUC_LowSNR", "AUC_HighSNR", "FPS", "Total_Frames")
            },
            "checkpoint_metadata": {
                key: self.loaded_checkpoint.get(key)
                for key in (
                    "epoch", "seed", "no_kd", "alpha", "beta_fg", "beta_bg", "gamma",
                    "mod_fg_mode", "mod_bg_mode", "distill_mask_downsample", "warmup_epochs",
                )
                if isinstance(self.loaded_checkpoint, dict) and key in self.loaded_checkpoint
            },
        }
        self.metrics_records.append(record)
        with open(self.metrics_json_path, "w", encoding="utf-8") as f:
            json.dump(json_safe({"runs": self.metrics_records}), f, indent=2, sort_keys=True)
        print(f"=> Structured metrics saved to {self.metrics_json_path}")

        thresholds = results.get("thresholds")
        pd_curve = results.get("Pd_curve")
        fa_curve = results.get("Fa_curve")
        if thresholds and pd_curve and fa_curve:
            self.save_threshold_curves(thresholds, pd_curve, fa_curve, fps, results, weight_name)

    def save_threshold_curves(self, thresholds, pd_curve, fa_curve, fps, results, weight_name):
        weight_stem = os.path.splitext(os.path.basename(weight_name))[0]
        csv_path = os.path.join(self.args.save_dir, f"threshold_curve_{weight_stem}.csv")
        with open(csv_path, "w") as f:
            f.write("threshold,Pd,Fa\n")
            for th, pd, fa in zip(thresholds, pd_curve, fa_curve):
                f.write(f"{th:.8f},{pd:.6f},{fa:.2e}\n")

        npz_path = os.path.join(self.args.save_dir, f"threshold_curve_{weight_stem}.npz")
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
    parser = argparse.ArgumentParser(
        description="Run causal streaming inference with TGSMNet-S."
    )
    parser.add_argument("--dataset", type=str, default="leo", choices=dataset_names())
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument(
        "--weights_dir",
        type=str,
        default=None,
        help="A .pth file or a directory containing .pth files.",
    )
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--student_base_c", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--align_size",
        type=int,
        default=None,
        help="Spatial padding alignment multiple at inference (defaults: 32 for leo/mirsdt, 8 for tsirmt).",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--decay_factor",
        type=float,
        default=0.98,
        help="SSM-state decay applied before each streaming update.",
    )
    parser.add_argument("--allow_partial_load", action="store_true")
    parser.add_argument("--append_metrics", action="store_true")

    args = parser.parse_args()
    spec = get_dataset_spec(args.dataset)
    args.data_dir = resolve_data_dir(spec, args.data_dir, args.data_root)
    args.align_size = spec.student_align_size if args.align_size is None else args.align_size
    args.weights_dir = resolve_weight_path(spec, "student", args.weights_dir)
    args.save_dir = args.save_dir or str(
        Path(__file__).resolve().parent / "outputs" / spec.name / "student_evaluation"
    )
    runner = StudentStreamInference(args)

    if os.path.isdir(args.weights_dir):
        weight_files = sorted(glob.glob(os.path.join(args.weights_dir, "*.pth")))
        print(f"Found {len(weight_files)} weight files in {args.weights_dir}")
    else:
        weight_files = [args.weights_dir]

    successful_runs = 0
    for weight_path in weight_files:
        weight_name = os.path.basename(weight_path)
        if runner.load_weights(weight_path):
            runner.run_single_weight(weight_name)
            successful_runs += 1
        else:
            print(f"Skipping {weight_name} due to loading error.")

    if successful_runs == 0:
        raise SystemExit("No checkpoint was evaluated successfully.")
    print(f"Inference completed successfully for {successful_runs} checkpoint(s).")
