"""
dataset/transforms.py
======================
Image transforms for training and validation.

Both use letterbox resize — preserves aspect ratio by scaling
the longest side to input_size and padding the shorter side
with gray (128,128,128).

Why letterbox over stretch?
  COCO images have many aspect ratios (landscape, portrait, square).
  Stretching distorts people/cars → hurts detection accuracy.
  Letterbox keeps geometry correct at the cost of padding pixels.

Box coordinate adjustment after letterbox:
  x_new = (x_norm * new_w + pad_left) / input_size
  y_new = (y_norm * new_h + pad_top)  / input_size

Training   : letterbox + random flip + color jitter + normalize
Validation : letterbox + normalize only (no augmentation)
"""

import torch
import torchvision.transforms.functional as TF
from PIL import Image
import random


def letterbox(image, input_size=320):
    """
    Resize image keeping aspect ratio, pad to square with gray.

    Args:
        image      : PIL Image (any size)
        input_size : int, target size (default 320)

    Returns:
        img_lb  : PIL Image of size (input_size, input_size)
        pad_left: int, pixels of left padding
        pad_top : int, pixels of top padding
        new_w   : int, scaled image width (before padding)
        new_h   : int, scaled image height (before padding)
    """
    W, H   = image.size
    scale  = input_size / max(W, H)
    new_w  = int(W * scale)
    new_h  = int(H * scale)

    # Resize keeping aspect ratio
    image  = image.resize((new_w, new_h), Image.BILINEAR)

    # Padding to reach input_size x input_size
    pad_left = (input_size - new_w) // 2
    pad_top  = (input_size - new_h) // 2
    pad_right  = input_size - new_w - pad_left
    pad_bottom = input_size - new_h - pad_top

    # Gray padding (128, 128, 128)
    img_lb = Image.new('RGB', (input_size, input_size), (114, 114, 114))
    img_lb.paste(image, (pad_left, pad_top))

    return img_lb, pad_left, pad_top, new_w, new_h


def adjust_boxes_letterbox(boxes, pad_left, pad_top,
                            new_w, new_h, input_size=320):
    """
    Adjust normalized box coordinates after letterbox.

    Args:
        boxes      : (N, 4) [x1,y1,x2,y2] normalized to original image
        pad_left   : int
        pad_top    : int
        new_w      : int, scaled image width
        new_h      : int, scaled image height
        input_size : int

    Returns:
        (N, 4) boxes normalized to the letterboxed image
    """
    if len(boxes) == 0:
        return boxes

    boxes = boxes.clone()
    # x coords: scale to new_w then shift by pad_left
    boxes[:, 0] = (boxes[:, 0] * new_w + pad_left) / input_size
    boxes[:, 2] = (boxes[:, 2] * new_w + pad_left) / input_size
    # y coords: scale to new_h then shift by pad_top
    boxes[:, 1] = (boxes[:, 1] * new_h + pad_top) / input_size
    boxes[:, 3] = (boxes[:, 3] * new_h + pad_top) / input_size

    return boxes.clamp(0.0, 1.0)


class TrainTransform:
    """
    Augmentation pipeline for training.

    Steps:
      1. Letterbox resize to input_size x input_size
      2. Adjust box coordinates for letterbox
      3. Random horizontal flip (p=0.5)
      4. Color jitter (brightness, contrast, saturation)
      5. Normalize with ImageNet mean/std
    """

    def __init__(self, input_size=320):
        self.input_size = input_size
        self.mean = [0.485, 0.456, 0.406]
        self.std  = [0.229, 0.224, 0.225]

    def __call__(self, image, boxes):
        """
        Args:
            image : PIL Image (any size)
            boxes : (N, 4) [x1,y1,x2,y2] normalized [0,1]

        Returns:
            image : (3, H, W) float tensor
            boxes : (N, 4) adjusted for letterbox + flip
        """
        # 1. Letterbox
        image, pad_left, pad_top, new_w, new_h = \
            letterbox(image, self.input_size)

        # 2. Adjust boxes for letterbox padding
        boxes = adjust_boxes_letterbox(
            boxes, pad_left, pad_top, new_w, new_h, self.input_size
        )

        # 3. Random horizontal flip
        if random.random() > 0.5:
            image = TF.hflip(image)
            if len(boxes) > 0:
                boxes[:, 0], boxes[:, 2] = \
                    1.0 - boxes[:, 2].clone(), 1.0 - boxes[:, 0].clone()

        # 4. Color jitter
        image = TF.adjust_brightness(image, 1.0 + random.uniform(-0.3, 0.3))
        image = TF.adjust_contrast(image,   1.0 + random.uniform(-0.3, 0.3))
        image = TF.adjust_saturation(image, 1.0 + random.uniform(-0.3, 0.3))

        # 5. To tensor + normalize
        image = TF.to_tensor(image)
        image = TF.normalize(image, self.mean, self.std)

        return image, boxes


class ValTransform:
    """
    Validation pipeline — letterbox and normalize only.
    No augmentation to ensure reproducible evaluation.
    """

    def __init__(self, input_size=320):
        self.input_size = input_size
        self.mean = [0.485, 0.456, 0.406]
        self.std  = [0.229, 0.224, 0.225]

    def __call__(self, image, boxes):
        """
        Args:
            image : PIL Image (any size)
            boxes : (N, 4) normalized [0,1]

        Returns:
            image : (3, H, W) float tensor
            boxes : (N, 4) adjusted for letterbox
        """
        # 1. Letterbox
        image, pad_left, pad_top, new_w, new_h = \
            letterbox(image, self.input_size)

        # 2. Adjust boxes
        boxes = adjust_boxes_letterbox(
            boxes, pad_left, pad_top, new_w, new_h, self.input_size
        )

        # 3. To tensor + normalize
        image = TF.to_tensor(image)
        image = TF.normalize(image, self.mean, self.std)

        return image, boxes