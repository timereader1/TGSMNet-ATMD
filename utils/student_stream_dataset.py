import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


class StudentStreamDataset(Dataset):
    """Frame-ordered evaluation data for causal student inference."""

    def __init__(self, dataset, root_dir, align_size=None):
        self.dataset = dataset
        self.root_dir = Path(root_dir)
        self.align_size = dataset.student_align_size if align_size is None else align_size
        self.sample_rate = dataset.inference_sample_rate
        split_path = self._first_existing(dataset.eval_splits)
        self.scene_names = [
            line.strip()
            for line in split_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.samples = self._build_samples()

    def _first_existing(self, candidates):
        for relative_path in candidates:
            path = self.root_dir / relative_path
            if path.is_file():
                return path
        choices = ", ".join(str(self.root_dir / path) for path in candidates)
        raise FileNotFoundError(f"Dataset split file not found. Checked: {choices}")

    def _scene_dirs(self, scene):
        if self.dataset.nested_scene_dirs:
            scene_root = self.root_dir / scene
            return scene_root / "images", scene_root / "masks"
        return self.root_dir / "images" / scene, self.root_dir / "masks" / scene

    def _build_samples(self):
        samples = []
        for scene in self.scene_names:
            image_dir, mask_dir = self._scene_dirs(scene)
            if not image_dir.is_dir():
                continue
            frames = sorted(
                filename
                for filename in os.listdir(image_dir)
                if Path(filename).suffix.lower() in self.dataset.extensions
            )
            frames = frames[:: self.sample_rate]
            samples.extend(
                {
                    "scene": scene,
                    "image_path": image_dir / filename,
                    "mask_path": mask_dir / filename,
                    "is_new_scene": index == 0,
                }
                for index, filename in enumerate(frames)
            )
        return samples

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _open_image(path, mode):
        with Image.open(path) as image:
            return image.convert(mode)

    def __getitem__(self, index):
        sample = self.samples[index]
        image = self._open_image(sample["image_path"], "I")
        mask = (
            self._open_image(sample["mask_path"], "L")
            if sample["mask_path"].is_file()
            else Image.new("L", image.size, 0)
        )

        image_tensor = torch.from_numpy(np.array(image, dtype=np.float32))
        mask_tensor = torch.from_numpy(np.array(mask, dtype=np.float32)) / 255.0
        image_tensor = (image_tensor - self.dataset.mean) / self.dataset.std
        height, width = image_tensor.shape
        original_size = torch.tensor((height, width))

        target_h = (height + self.align_size - 1) // self.align_size * self.align_size
        target_w = (width + self.align_size - 1) // self.align_size * self.align_size
        padding = (0, target_w - width, 0, target_h - height)
        image_tensor = F.pad(image_tensor.unsqueeze(0), padding, value=0.0)
        mask_tensor = F.pad(mask_tensor.unsqueeze(0), padding, value=0.0)

        return (
            image_tensor,
            (mask_tensor > 0).float(),
            original_size,
            sample["scene"],
            sample["is_new_scene"],
        )
