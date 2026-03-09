"""
dataset/coco_dataset.py
========================
COCO-format dataset for mini_coco.

Loads images and annotations from:
    data/mini_coco/{train,valid,test}/
    data/mini_coco/annotations/instances_{train,val,test}.json

COCO category IDs are non-contiguous (1,3,4,6,17,18,44,62,72,73).
Maps them to contiguous class indices 0-9 using coco_id_to_idx
from config.yaml.

Boxes are stored in COCO format [x, y, w, h] in pixels.
We convert to [x1, y1, x2, y2] normalized [0, 1].

Usage:
    from dataset.coco_dataset import CocoDataset
    from dataset.transforms   import TrainTransform

    ds = CocoDataset(
        img_dir    = "data/mini_coco/train",
        ann_file   = "data/mini_coco/annotations/instances_train.json",
        transform  = TrainTransform(320),
        coco_id_to_idx = {1:0, 3:1, 4:2, 6:3, 17:4, 18:5, 44:6, 62:7, 72:8, 73:9}
    )
    image, boxes, labels = ds[0]
"""

import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image


class CocoDataset(Dataset):

    def __init__(self, img_dir, ann_file, transform=None,
                 coco_id_to_idx=None):
        """
        Args:
            img_dir        : path to image directory
            ann_file       : path to COCO annotation JSON
            transform      : TrainTransform or ValTransform
            coco_id_to_idx : dict mapping COCO category id → class index
        """
        self.img_dir        = os.path.abspath(img_dir)
        self.transform      = transform
        self.coco_id_to_idx = coco_id_to_idx or {}

        # Load annotations
        with open(ann_file, 'r') as f:
            data = json.load(f)

        # Build image id → file name map
        self.id_to_file = {
            img['id']: img['file_name']
            for img in data['images']
        }

        # Build image id → image size map
        self.id_to_size = {
            img['id']: (img['width'], img['height'])
            for img in data['images']
        }

        # Group annotations by image id
        ann_by_image = {}
        for ann in data['annotations']:
            img_id = ann['image_id']
            if img_id not in ann_by_image:
                ann_by_image[img_id] = []
            # Only include categories in our mapping
            if ann['category_id'] in self.coco_id_to_idx:
                ann_by_image[img_id].append(ann)

        # Build ordered list of image ids
        self.image_ids = sorted(self.id_to_file.keys())
        self.ann_by_image = ann_by_image

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id   = self.image_ids[idx]
        filename = self.id_to_file[img_id]
        W, H     = self.id_to_size[img_id]

        # Load image — normalize separators for Windows compatibility
        filename = os.path.basename(filename)
        filename = filename.replace('.jpeg', '.jpg')
        img_path = os.path.join(self.img_dir, filename)
        image    = Image.open(img_path).convert('RGB')

        # Load annotations
        anns     = self.ann_by_image.get(img_id, [])
        boxes    = []
        labels   = []

        for ann in anns:
            # COCO box: [x, y, w, h] in pixels
            x, y, w, h = ann['bbox']

            # Skip degenerate boxes
            if w < 1 or h < 1:
                continue

            # Convert to [x1,y1,x2,y2] normalized
            x1 = x / W
            y1 = y / H
            x2 = (x + w) / W
            y2 = (y + h) / H

            # Clamp to [0,1]
            x1 = max(0.0, min(1.0, x1))
            y1 = max(0.0, min(1.0, y1))
            x2 = max(0.0, min(1.0, x2))
            y2 = max(0.0, min(1.0, y2))

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(self.coco_id_to_idx[ann['category_id']])

        if len(boxes) > 0:
            boxes  = torch.tensor(boxes,  dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.long)
        else:
            boxes  = torch.zeros(0, 4, dtype=torch.float32)
            labels = torch.zeros(0,    dtype=torch.long)

        # Apply transform
        if self.transform is not None:
            image, boxes = self.transform(image, boxes)
        else:
            import torchvision.transforms.functional as TF
            image = TF.to_tensor(image)

        return image, boxes, labels