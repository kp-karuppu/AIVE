"""
dataset/synthetic_dataset.py
=============================
Synthetic dataset for benchmarking only.

Generates random images with random boxes.
Used in benchmark.py to measure FPS and latency
without needing the real dataset.

NOT used for training or evaluation.
"""

import torch
from torch.utils.data import Dataset


class SyntheticDataset(Dataset):

    def __init__(self, num_images=100, img_size=320,
                 num_classes=10, max_objects=5):
        self.num_images  = num_images
        self.img_size    = img_size
        self.num_classes = num_classes
        self.max_objects = max_objects

    def __len__(self):
        return self.num_images

    def __getitem__(self, idx):
        # Random image
        image = torch.rand(3, self.img_size, self.img_size)

        # Random boxes
        n      = torch.randint(1, self.max_objects + 1, (1,)).item()
        coords = torch.rand(n, 4)
        boxes  = torch.stack([
            coords[:, 0].clamp(0, 0.5),
            coords[:, 1].clamp(0, 0.5),
            coords[:, 0].clamp(0, 0.5) + coords[:, 2] * 0.4 + 0.05,
            coords[:, 1].clamp(0, 0.5) + coords[:, 3] * 0.4 + 0.05,
        ], dim=1).clamp(0, 1)

        labels = torch.randint(0, self.num_classes, (n,))

        return image, boxes, labels
