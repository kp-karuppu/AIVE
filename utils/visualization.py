"""
utils/visualization.py
=======================
Visualization utilities for debugging and qualitative evaluation.

Functions:
    draw_boxes          — draw GT or predicted boxes on an image tensor
    save_prediction_grid — save a grid of images with predictions
    plot_training_curves — plot loss and mAP curves from CSV log

All functions are defensive — they never crash training.
Failures are caught and printed as warnings.
"""

import os
import torch


# COCO class names for mini_coco dataset (index → name)
CLASS_NAMES = [
    'person', 'car', 'motorcycle', 'bus',
    'cat', 'dog', 'bottle', 'chair', 'tv', 'laptop'
]

# Colors per class (RGB tuples)
COLORS = [
    (255,  59,  48),   # person     — red
    ( 52, 199,  89),   # car        — green
    (  0, 122, 255),   # motorcycle — blue
    (255, 149,   0),   # bus        — orange
    (175,  82, 222),   # cat        — purple
    ( 90, 200, 250),   # dog        — cyan
    (255, 204,   0),   # bottle     — yellow
    (255,  45,  85),   # chair      — pink
    ( 88, 86, 214),    # tv         — indigo
    ( 52, 170, 220),   # laptop     — light blue
]


def draw_boxes(image_tensor, boxes, labels=None, scores=None,
               color_by_class=True):
    """
    Draw bounding boxes on an image tensor.
    Returns a PIL Image.

    Args:
        image_tensor  : (3, H, W) float tensor, values in [0,1]
        boxes         : (N, 4) [x1,y1,x2,y2] normalized [0,1]
        labels        : (N,) int class indices (optional)
        scores        : (N,) float confidence scores (optional)
        color_by_class: bool, use class-specific colors

    Returns:
        PIL.Image or None if PIL not available
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("Warning: PIL not available — skipping visualization")
        return None

    # Convert tensor to PIL
    img = image_tensor.detach().cpu()
    img = (img * 255).clamp(0, 255).byte()
    img = img.permute(1, 2, 0).numpy()
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)

    H, W = image_tensor.shape[1], image_tensor.shape[2]

    for i, box in enumerate(boxes):
        x1 = int(box[0].item() * W)
        y1 = int(box[1].item() * H)
        x2 = int(box[2].item() * W)
        y2 = int(box[3].item() * H)

        # Color
        if color_by_class and labels is not None:
            cls_idx = labels[i].item() if hasattr(labels[i], 'item') else labels[i]
            color   = COLORS[cls_idx % len(COLORS)]
        else:
            color = (0, 255, 0)

        # Draw box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        # Draw label
        label_parts = []
        if labels is not None:
            cls_idx = labels[i].item() if hasattr(labels[i], 'item') else labels[i]
            label_parts.append(CLASS_NAMES[cls_idx] if cls_idx < len(CLASS_NAMES)
                                else str(cls_idx))
        if scores is not None:
            label_parts.append(f"{scores[i]:.2f}")

        if label_parts:
            text = " ".join(label_parts)
            draw.rectangle([x1, y1 - 12, x1 + len(text) * 6, y1],
                           fill=color)
            draw.text((x1 + 1, y1 - 11), text, fill=(255, 255, 255))

    return pil


def save_prediction_grid(images, gt_boxes_list, gt_labels_list,
                          pred_boxes_list, pred_scores_list, pred_labels_list,
                          save_path, max_images=4):
    """
    Save a side-by-side grid: GT boxes | Predicted boxes.

    Args:
        images           : (B, 3, H, W) image batch
        gt_boxes_list    : list of B tensors (N, 4)
        gt_labels_list   : list of B tensors (N,)
        pred_boxes_list  : list of B tensors (K, 4)
        pred_scores_list : list of B tensors (K,)
        pred_labels_list : list of B tensors (K,)
        save_path        : str, output file path
        max_images       : int, max images to show
    """
    try:
        from PIL import Image
    except ImportError:
        print("Warning: PIL not available — skipping save_prediction_grid")
        return

    try:
        B = min(len(images), max_images)
        H, W = images.shape[2], images.shape[3]
        grid_w = W * 2 * B
        grid_h = H
        grid   = Image.new('RGB', (grid_w, grid_h), (30, 30, 30))

        for b in range(B):
            # GT
            gt_img = draw_boxes(images[b], gt_boxes_list[b],
                                 gt_labels_list[b])
            # Pred
            pred_img = draw_boxes(images[b], pred_boxes_list[b],
                                   pred_labels_list[b], pred_scores_list[b])

            if gt_img:
                grid.paste(gt_img,   (b * W * 2,     0))
            if pred_img:
                grid.paste(pred_img, (b * W * 2 + W, 0))

        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        grid.save(save_path)
        print(f"Saved prediction grid: {save_path}")

    except Exception as e:
        print(f"Warning: save_prediction_grid failed — {e}")


def plot_training_curves(csv_path, save_path=None):
    """
    Plot loss and mAP curves from a training log CSV.

    Args:
        csv_path  : str, path to logger CSV file
        save_path : str, where to save the plot (optional)
                    If None, displays interactively
    """
    try:
        import csv
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not available — skipping plot")
        return

    try:
        epochs     = []
        losses     = []
        maps       = []

        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                epochs.append(int(row['epoch']))
                losses.append(float(row['loss_total']))
                maps.append(float(row['mAP']))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(epochs, losses, 'b-', linewidth=2)
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.grid(True, alpha=0.3)

        ax2.plot(epochs, maps, 'g-', linewidth=2)
        ax2.set_title('Validation mAP@0.5')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('mAP')
        ax2.set_ylim(0, 1)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved training curves: {save_path}")
        else:
            plt.show()

        plt.close()

    except Exception as e:
        print(f"Warning: plot_training_curves failed — {e}")
