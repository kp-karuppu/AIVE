"""
dataset/collate_fn.py
======================
Custom collate function for the DataLoader.

Problem:
  Standard DataLoader collate_fn stacks tensors along batch dim.
  But GT boxes and labels have variable length per image
  (image 1 may have 3 objects, image 2 may have 7).
  torch.stack() fails on variable-length tensors.

Solution:
  Stack images normally (all same shape: 3 x 320 x 320).
  Keep boxes and labels as a Python list of per-image tensors.

Usage:
    loader = DataLoader(dataset, batch_size=8,
                        collate_fn=collate_fn)

    for images, gt_boxes_list, gt_labels_list in loader:
        # images         : (B, 3, 320, 320)
        # gt_boxes_list  : list of B tensors, each (N_i, 4)
        # gt_labels_list : list of B tensors, each (N_i,)
"""

import torch


def collate_fn(batch):
    """
    Args:
        batch : list of (image, boxes, labels) tuples

    Returns:
        images         : (B, 3, H, W) stacked tensor
        gt_boxes_list  : list of B tensors
        gt_labels_list : list of B tensors
    """
    images         = []
    gt_boxes_list  = []
    gt_labels_list = []

    for image, boxes, labels in batch:
        images.append(image)
        gt_boxes_list.append(boxes)
        gt_labels_list.append(labels)

    images = torch.stack(images, dim=0)

    return images, gt_boxes_list, gt_labels_list
