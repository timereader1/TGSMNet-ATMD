import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


class TeacherSequenceDataset(Dataset):
    """Sequence clips for teacher training/evaluation and student distillation."""

    def __init__(
        self,
        dataset,
        root_dir,
        mode="train",
        time_steps=24,
        crop_size=256,
        stride=1,
        sample_rate=None,
    ):
        self.dataset = dataset
        self.root_dir = Path(root_dir)
        self.mode = mode
        self.time_steps = time_steps
        self.crop_size = crop_size
        self.stride = stride
        self.sample_rate = (
            dataset.train_sample_rate if sample_rate is None else sample_rate
        )
        self.images_dir = str(self.root_dir / "images")
        self.masks_dir = str(self.root_dir / "masks")

        split_candidates = dataset.train_splits if mode == "train" else dataset.eval_splits
        split_path = self._first_existing(split_candidates)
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
            for start in range(0, len(frames) - self.time_steps + 1, self.stride):
                samples.append(
                    {
                        "scene": scene,
                        "scene_img_dir": str(image_dir),
                        "scene_mask_dir": str(mask_dir),
                        "frames": frames[start : start + self.time_steps],
                    }
                )
        return samples

    def __len__(self):
        return len(self.samples) // self.sample_rate

    @staticmethod
    def _open_image(path, mode):
        with Image.open(path) as image:
            return image.convert(mode)

    def _load_clip(self, sample):
        image_dir = Path(sample["scene_img_dir"])
        mask_dir = Path(sample["scene_mask_dir"])
        images = []
        masks = []
        for filename in sample["frames"]:
            image = self._open_image(image_dir / filename, "I")
            mask_path = mask_dir / filename
            mask = (
                self._open_image(mask_path, "L")
                if mask_path.is_file()
                else Image.new("L", image.size, 0)
            )
            images.append(image)
            masks.append(mask)
        return images, masks

    def _target_aware_crop(self, width, height, masks):
        top = random.randint(0, max(0, height - self.crop_size))
        left = random.randint(0, max(0, width - self.crop_size))
        if random.random() >= 0.8:
            return top, left

        valid_pixels = torch.nonzero(masks > 0)
        if valid_pixels.numel() == 0:
            return top, left

        target = valid_pixels[random.randint(0, valid_pixels.size(0) - 1)]
        center_y = target[1].item()
        center_x = target[2].item()
        min_top = max(0, center_y - self.crop_size)
        max_top = min(center_y, height - self.crop_size)
        min_left = max(0, center_x - self.crop_size)
        max_left = min(center_x, width - self.crop_size)
        if min_top <= max_top:
            top = random.randint(min_top, max_top)
        if min_left <= max_left:
            left = random.randint(min_left, max_left)
        return top, left

    @staticmethod
    def _flip_pil(items, transpose):
        return [item.transpose(transpose) for item in items]

    def _to_tensors(self, images, masks):
        image_tensor = torch.stack(
            [torch.from_numpy(np.array(image, dtype=np.float32)) for image in images]
        )
        mask_tensor = torch.stack(
            [
                torch.from_numpy(np.array(mask, dtype=np.float32)) / 255.0
                for mask in masks
            ]
        )
        image_tensor = (image_tensor - self.dataset.mean) / self.dataset.std
        return image_tensor, mask_tensor

    def _pad_to_crop_size(self, images, masks):
        height, width = images.shape[-2:]
        pad_h = max(0, self.crop_size - height)
        pad_w = max(0, self.crop_size - width)
        if pad_h or pad_w:
            padding = (0, pad_w, 0, pad_h)
            images = F.pad(images, padding, value=0.0)
            masks = F.pad(masks, padding, value=0.0)
        return images, masks

    def _transform_nested_layout(self, images, masks):
        do_hflip = self.mode == "train" and random.random() < 0.5
        do_vflip = self.mode == "train" and random.random() < 0.5
        if do_hflip:
            images = self._flip_pil(images, Image.Transpose.FLIP_LEFT_RIGHT)
            masks = self._flip_pil(masks, Image.Transpose.FLIP_LEFT_RIGHT)
        if do_vflip:
            images = self._flip_pil(images, Image.Transpose.FLIP_TOP_BOTTOM)
            masks = self._flip_pil(masks, Image.Transpose.FLIP_TOP_BOTTOM)

        images, masks = self._to_tensors(images, masks)
        images, masks = self._pad_to_crop_size(images, masks)
        height, width = images.shape[-2:]
        if self.mode == "train":
            top, left = self._target_aware_crop(width, height, masks)
        elif self.mode == "val":
            top = (height - self.crop_size) // 2
            left = (width - self.crop_size) // 2
        else:
            top = left = 0
        images = images[:, top : top + self.crop_size, left : left + self.crop_size]
        masks = masks[:, top : top + self.crop_size, left : left + self.crop_size]
        return images, masks

    def _transform_shared_layout(self, images, masks):
        width, height = images[0].size
        need_padding = height < self.crop_size or width < self.crop_size
        top = left = 0
        crop_height, crop_width = height, width

        mask_uint8 = torch.from_numpy(
            np.stack([np.array(mask, dtype=np.uint8) for mask in masks])
        )
        if not need_padding and self.mode == "train":
            top, left = self._target_aware_crop(width, height, mask_uint8)
            crop_height = crop_width = self.crop_size
        elif not need_padding and self.mode == "val":
            top = (height - self.crop_size) // 2
            left = (width - self.crop_size) // 2
            crop_height = crop_width = self.crop_size

        if not need_padding:
            box = (left, top, left + crop_width, top + crop_height)
            images = [image.crop(box) for image in images]
            masks = [mask.crop(box) for mask in masks]

        if self.mode == "train" and random.random() < 0.5:
            images = self._flip_pil(images, Image.Transpose.FLIP_LEFT_RIGHT)
            masks = self._flip_pil(masks, Image.Transpose.FLIP_LEFT_RIGHT)
        if self.mode == "train" and random.random() < 0.5:
            images = self._flip_pil(images, Image.Transpose.FLIP_TOP_BOTTOM)
            masks = self._flip_pil(masks, Image.Transpose.FLIP_TOP_BOTTOM)

        images, masks = self._to_tensors(images, masks)
        if need_padding:
            images, masks = self._pad_to_crop_size(images, masks)
        return images, masks

    def __getitem__(self, index):
        sample = random.choice(self.samples) if self.mode == "train" else self.samples[index]
        images, masks = self._load_clip(sample)
        if self.dataset.nested_scene_dirs:
            images, masks = self._transform_nested_layout(images, masks)
        else:
            images, masks = self._transform_shared_layout(images, masks)

        if self.mode == "train" and random.random() < 0.5:
            images = torch.flip(images, dims=(0,))
            masks = torch.flip(masks, dims=(0,))
        if self.mode == "train" and random.random() < 0.5:
            images = images.transpose(1, 2)
            masks = masks.transpose(1, 2)

        masks = (masks > 0).float()
        return images.unsqueeze(1).contiguous(), masks.unsqueeze(1).contiguous()
