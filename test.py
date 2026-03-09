import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.ops import nms, box_iou
from PIL import Image
from torchvision.ops import nms
import json, os, math
import numpy as np
import time

device = "cuda" if torch.cuda.is_available() else "cpu"




class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.act(out)

        return out

class ScratchBackbone(nn.Module):
    def __init__(self):
        super().__init__()

        # -------- Stem --------
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),

            nn.Conv2d(32, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU()
        )

        # -------- Stage 1 (80x80) --------
        self.down1 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU()
        )

        self.stage1 = nn.Sequential(
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64)
        )

        # -------- Stage 2 (40x40) --------
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU()
        )

        self.stage2 = nn.Sequential(
            ResidualBlock(96),
            ResidualBlock(96),
            ResidualBlock(96)
        )

        # Weight initialization (important for scratch)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):

        x = self.stem(x)      # 160×160×32
        x = self.down1(x)     # 80×80×64
        feat_80 = self.stage1(x)

        x = self.down2(feat_80)  # 40×40×96
        feat_40 = self.stage2(x)

        return feat_80, feat_40

class FastLocalCosineAttention(nn.Module):
    def __init__(self, channels, kernel_size=5):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size

        # depthwise conv to compute local dot products
        self.dw = nn.Conv2d(
            channels,
            channels,
            kernel_size,
            padding=kernel_size//2,
            groups=channels,
            bias=False
        )

        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):

        # compute local dot-like response
        local_dot = self.dw(x)

        # compute norms
        x_norm = torch.sqrt(torch.sum(x * x, dim=1, keepdim=True) + 1e-6)

        # approximate neighbor norm using average pooling
        pooled = F.avg_pool2d(x_norm, self.kernel_size, stride=1,
                              padding=self.kernel_size//2)

        cosine = local_dot / (pooled + 1e-6)

        attn = torch.sigmoid(cosine)

        out = x * attn

        return x + out

class GlobalAttention(nn.Module):
    def __init__(self, channels, d=32):
        super().__init__()
        self.q = nn.Linear(channels, d)
        self.k = nn.Linear(channels, d)
        self.v = nn.Linear(channels, d)
        self.proj = nn.Linear(d, channels)

    def forward(self, x):
        B, C, H, W = x.shape

        pooled = F.avg_pool2d(x, 4)  # 40x40 → 10x10
        tokens = pooled.flatten(2).permute(0, 2, 1)

        Q = self.q(tokens)
        K = self.k(tokens)
        V = self.v(tokens)

        attn = torch.softmax(
            Q @ K.transpose(-2, -1) / math.sqrt(Q.shape[-1]),
            dim=-1
        )

        out = attn @ V
        out = self.proj(out)

        out = out.permute(0, 2, 1).reshape(B, C, 10, 10)
        out = F.interpolate(out, size=(H, W), mode='nearest')

        return x + out



class HybridBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.local = FastLocalCosineAttention(channels)
        self.global_attn = GlobalAttention(channels)

        # Learnable weights (start small)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta  = nn.Parameter(torch.tensor(0.5))

        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x):

        x_local = self.local(x)
        x_global = self.global_attn(x)

        # CPU-efficient fusion
        out = x + self.alpha * (x_local - x) + self.beta * (x_global - x)

        return self.norm(out)

class HybridBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = ScratchBackbone()
        self.hybrid = HybridBlock(96)

    def forward(self, x):

        feat_80, feat_40 = self.backbone(x)

        feat_40 = self.hybrid(feat_40)

        return feat_80, feat_40
    
# =========================================================
# 1️⃣ CIoU LOSS
# =========================================================

def ciou_loss(pred_boxes, target_boxes):

    # pred_boxes & target_boxes: (N,4)
    # Format: (cx, cy, w, h) normalized

    px, py, pw, ph = pred_boxes[:,0], pred_boxes[:,1], pred_boxes[:,2], pred_boxes[:,3]
    tx, ty, tw, th = target_boxes[:,0], target_boxes[:,1], target_boxes[:,2], target_boxes[:,3]

    # Convert to corners
    px1 = px - pw/2
    py1 = py - ph/2
    px2 = px + pw/2
    py2 = py + ph/2

    tx1 = tx - tw/2
    ty1 = ty - th/2
    tx2 = tx + tw/2
    ty2 = ty + th/2

    # Intersection
    inter_x1 = torch.max(px1, tx1)
    inter_y1 = torch.max(py1, ty1)
    inter_x2 = torch.min(px2, tx2)
    inter_y2 = torch.min(py2, ty2)

    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * \
                 torch.clamp(inter_y2 - inter_y1, min=0)

    area_p = (px2 - px1) * (py2 - py1)
    area_t = (tx2 - tx1) * (ty2 - ty1)

    union = area_p + area_t - inter_area + 1e-7
    iou = inter_area / union

    # Center distance
    center_dist = (px - tx)**2 + (py - ty)**2

    # Enclosing box
    enc_x1 = torch.min(px1, tx1)
    enc_y1 = torch.min(py1, ty1)
    enc_x2 = torch.max(px2, tx2)
    enc_y2 = torch.max(py2, ty2)

    enc_diag = (enc_x2 - enc_x1)**2 + \
               (enc_y2 - enc_y1)**2 + 1e-7

    # Aspect ratio term
    atan_diff = torch.atan(tw / (th + 1e-7)) - \
                torch.atan(pw / (ph + 1e-7))

    v = (4.0 / (math.pi**2)) * (atan_diff ** 2)

    alpha = v / (1 - iou + v + 1e-7)

    ciou = iou - (center_dist / enc_diag) - alpha * v

    return 1 - ciou.mean()

# =========================================================
#  COMPLETE DETECTION LOSS
# =========================================================
# =========================================================
#  FOCAL LOSS (FOR OBJECTNESS)
# =========================================================

def focal_loss(pred, target, alpha=0.25, gamma=2.0):

    prob = torch.sigmoid(pred)
    ce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")

    p_t = prob * target + (1 - prob) * (1 - target)
    loss = ce * ((1 - p_t) ** gamma)

    return loss.mean()


# =========================================================
# SINGLE SCALE LOSS (L1 WARMUP VERSION)
# =========================================================
def single_scale_loss(pred, target, use_ciou=False):

    pred = pred.permute(0, 2, 3, 1).contiguous()

    obj_target = target[..., 4]
    pos_mask = obj_target == 1

    # -------------------------------------------------
    # BOX LOSS
    # -------------------------------------------------
    pred_boxes = torch.sigmoid(pred[..., :4])

    if pos_mask.sum() > 0:

        if use_ciou:
            # convert to (N,4)
            box_loss = ciou_loss(
                pred_boxes[pos_mask],
                target[..., :4][pos_mask]
            )
        else:
            box_loss = F.l1_loss(
                pred_boxes[pos_mask],
                target[..., :4][pos_mask]
            )
    else:
        box_loss = torch.tensor(0.0, device=pred.device)

    # -------------------------------------------------
    # OBJECTNESS
    # -------------------------------------------------
    obj_pred = pred[..., 4]

    pos_mask = obj_target > 0
    neg_mask = obj_target == 0

    # Positive
    if pos_mask.sum() > 0:
        obj_loss_pos = F.binary_cross_entropy_with_logits(
            obj_pred[pos_mask],
            obj_target[pos_mask]
        )
    else:
        obj_loss_pos = torch.tensor(0.0, device=pred.device)

    # Negative (very small weight)
    if neg_mask.sum() > 0:
        obj_loss_neg = F.binary_cross_entropy_with_logits(
            obj_pred[neg_mask],
            obj_target[neg_mask]
        )
    else:
        obj_loss_neg = torch.tensor(0.0, device=pred.device)

    obj_loss = obj_loss_pos + 0.05 * obj_loss_neg

    # -------------------------------------------------
    # CLASS LOSS (only positive)
    # -------------------------------------------------
    if pos_mask.sum() > 0:
        cls_loss = F.binary_cross_entropy_with_logits(
            pred[..., 5:][pos_mask],
            target[..., 5:][pos_mask]
        )
    else:
        cls_loss = torch.tensor(0.0, device=pred.device)

    return 2.0 * box_loss + 1.0 * obj_loss + 1.0 * cls_loss


# =========================================================
# MULTI-SCALE LOSS
# =========================================================
def detection_loss(preds, target_80, target_40, use_ciou=False):

    out_80, out_40 = preds

    loss_80 = single_scale_loss(out_80, target_80, use_ciou)
    loss_40 = single_scale_loss(out_40, target_40, use_ciou)

    return loss_80 + loss_40

def decode_single_scale(pred, conf_thres=0.25):

    device = pred.device
    B, C, H, W = pred.shape

    pred = pred.permute(0, 2, 3, 1).contiguous()

    # ---- Create grid ----
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, device=device),
        torch.arange(W, device=device),
        indexing="ij"
    )

    grid_x = grid_x.unsqueeze(0).expand(B, -1, -1)
    grid_y = grid_y.unsqueeze(0).expand(B, -1, -1)

    # ---- Predictions ----
    box = pred[..., :4]
    obj = torch.sigmoid(pred[..., 4])          # (B,H,W)
    cls = torch.sigmoid(pred[..., 5:])         # (B,H,W,C)

    # Multiply objectness with class scores
    scores_all = obj.unsqueeze(-1) * cls       # (B,H,W,C)

    # Best class per cell
    scores, labels = torch.max(scores_all, dim=-1)  # (B,H,W)

    mask = scores > conf_thres

    if mask.sum() == 0:
        return (
            torch.zeros((0, 4), device=device),
            torch.zeros((0,), device=device),
            torch.zeros((0,), device=device),
        )

    # Apply mask
    box = box[mask]
    scores = scores[mask]
    labels = labels[mask]
    gx = grid_x[mask]
    gy = grid_y[mask]

    # Decode box
    cx = (gx + torch.sigmoid(box[:, 0])) / W
    cy = (gy + torch.sigmoid(box[:, 1])) / H
    w  = torch.exp(box[:, 2])
    h  = torch.exp(box[:, 3])

    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2

    boxes = torch.stack([x1, y1, x2, y2], dim=1)

    return boxes, scores, labels



def decode_full(preds, conf_thres=0.25, iou_thres=0.5):

    out_80, out_40 = preds

    b80, s80, l80 = decode_single_scale(out_80, conf_thres)
    b40, s40, l40 = decode_single_scale(out_40, conf_thres)

    boxes = torch.cat([b80, b40], dim=0)
    scores = torch.cat([s80, s40], dim=0)
    labels = torch.cat([l80, l40], dim=0)

    if boxes.shape[0] == 0:
        return boxes, scores, labels

    keep = nms(boxes, scores, iou_thres)

    return boxes[keep], scores[keep], labels[keep]

def compute_ap(recall, precision):
    """
    Compute AP using area under curve (numerical integration) mAP@0.5 calculation
    """
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([1.0], precision, [0.0]))

    # Make precision monotonic
    for i in range(len(precision) - 1, 0, -1):
        precision[i - 1] = np.maximum(precision[i - 1], precision[i])

    return np.trapezoid(precision, recall)

def evaluate_metrics(model, dataloader, device, iou_thres=0.5):

    model.eval()

    all_scores = []
    all_tp = []
    all_fp = []
    total_gt = 0

    with torch.no_grad():

        for imgs, t80, t40 in dataloader:

            imgs = imgs.to(device)
            preds = model(imgs)

            for b in range(imgs.shape[0]):

                boxes_pred, scores_pred, _ = decode_full(
                    (preds[0][b:b+1], preds[1][b:b+1])
                )

                gt_boxes = []
                for grid in [t80[b], t40[b]]:
                    H, W, _ = grid.shape
                    for i in range(H):
                        for j in range(W):
                            if grid[i, j, 4] == 1:

                                cx, cy, w, h = grid[i, j, :4]
                                cx = (j + cx) / W
                                cy = (i + cy) / H

                                x1 = cx - w / 2
                                y1 = cy - h / 2
                                x2 = cx + w / 2
                                y2 = cy + h / 2

                                gt_boxes.append(
                                    torch.tensor([x1, y1, x2, y2]).to(device)
                                )

            total_gt += len(gt_boxes)

            if len(gt_boxes) == 0 or boxes_pred.shape[0] == 0:
                continue

            matched = set()

            for i, box in enumerate(boxes_pred):

                best_iou = 0
                best_gt = -1

                for j, gt in enumerate(gt_boxes):

                    if j in matched:
                        continue

                    iou = box_iou(
                        box.unsqueeze(0),
                        gt.unsqueeze(0)
                    ).item()

                    if iou > best_iou:
                        best_iou = iou
                        best_gt = j

                all_scores.append(scores_pred[i].item())

                if best_iou >= iou_thres:
                    all_tp.append(1)
                    all_fp.append(0)
                    matched.add(best_gt)
                else:
                    all_tp.append(0)
                    all_fp.append(1)

    if total_gt == 0 or len(all_scores) == 0:
        return 0, 0, 0, 0

    scores = np.array(all_scores)
    tp = np.array(all_tp)
    fp = np.array(all_fp)

    idx = np.argsort(-scores)
    tp = tp[idx]
    fp = fp[idx]

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recall_curve = tp_cum / (total_gt + 1e-6)
    precision_curve = tp_cum / (tp_cum + fp_cum + 1e-6)

    # ----- AP -----
    ap = compute_ap(recall_curve, precision_curve)

    # ----- Final Metrics -----
    precision = precision_curve[-1]
    recall = recall_curve[-1]

    f1 = 2 * precision * recall / (precision + recall + 1e-6)

    return ap, precision, recall, f1

class LightBiFPN(nn.Module):
    def __init__(self):
        super().__init__()

        # Channel alignment
        self.reduce_40 = nn.Conv2d(96, 64, 1)
        self.expand_80 = nn.Conv2d(64, 96, 1)

        # Depthwise smoothing (CPU friendly)
        self.smooth_80 = nn.Conv2d(64, 64, 3, padding=1, groups=64)
        self.smooth_40 = nn.Conv2d(96, 96, 3, padding=1, groups=96)

    def forward(self, feat_80, feat_40):

        # ---- Top-down ----
        f40_reduced = self.reduce_40(feat_40)
        up_40 = F.interpolate(f40_reduced,
                              size=feat_80.shape[-2:],
                              mode="nearest")

        fused_80 = feat_80 + up_40
        fused_80 = self.smooth_80(fused_80)

        # ---- Bottom-up ----
        down_80 = F.avg_pool2d(fused_80, 2)
        down_80_expanded = self.expand_80(down_80)

        fused_40 = feat_40 + down_80_expanded
        fused_40 = self.smooth_40(fused_40)

        return fused_80, fused_40
    
class DetectionHead(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU()
        )

        self.pred = nn.Conv2d(
            in_channels,
            4 + 1 + num_classes,
            1
        )



    def forward(self, x):
        x = self.conv(x)
        return self.pred(x)

class FullDetector(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.backbone = ScratchBackbone()
        self.hybrid = HybridBlock(96)
        self.bifpn = LightBiFPN()

        self.head_80 = DetectionHead(64, num_classes)
        self.head_40 = DetectionHead(96, num_classes)

    def forward(self, x):

        feat_80, feat_40 = self.backbone(x)

        feat_40 = self.hybrid(feat_40)

        fpn_80, fpn_40 = self.bifpn(feat_80, feat_40)

        out_80 = self.head_80(fpn_80)
        out_40 = self.head_40(fpn_40)

        return out_80, out_40


# =========================================================
# MINI COCO DATASET (MULTI-SCALE)
# =========================================================

# =========================================================
# SOFT 3x3 CENTER ASSIGNMENT
# =========================================================
def assign_soft_region(target, grid_size, cx, cy, w, h, cls_id):

    gx = int(cx * grid_size)
    gy = int(cy * grid_size)

    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:

            ny = gy + dy
            nx = gx + dx

            if 0 <= ny < grid_size and 0 <= nx < grid_size:

                dist = abs(dx) + abs(dy)

                if dist == 0:
                    weight = 1.0
                elif dist == 1:
                    weight = 0.6
                else:
                    weight = 0.3

                tx = cx * grid_size - nx
                ty = cy * grid_size - ny

                target[ny, nx, 0:4] = torch.tensor(
                    [tx, ty, w, h], dtype=torch.float32
                )

                target[ny, nx, 4] = weight
                target[ny, nx, 5 + cls_id] = 1

class MiniCOCODataset(Dataset):
    def __init__(self, root, split):

        self.img_dir = os.path.join(root, split)
        self.ann_file = os.path.join(root, "annotations",
                                     f"instances_{split}.json")

        with open(self.ann_file) as f:
            coco = json.load(f)

        self.images = coco["images"]
        self.annotations = coco["annotations"]

        self.cat_id_to_idx = {
            cat["id"]: idx
            for idx, cat in enumerate(coco["categories"])
        }

        self.num_classes = len(coco["categories"])

        self.transform = transforms.Compose([
            transforms.Resize((320, 320)),
            transforms.ToTensor()
        ])

        # build image_id -> annotations mapping
        self.img_to_anns = {}
        for ann in self.annotations:
            self.img_to_anns.setdefault(
                ann["image_id"], []).append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        img_info = self.images[idx]
        img_path = os.path.join(self.img_dir,
                                img_info["file_name"])

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        grid_80 = torch.zeros(80, 80, 5 + self.num_classes)
        grid_40 = torch.zeros(40, 40, 5 + self.num_classes)

        anns = self.img_to_anns.get(img_info["id"], [])

        for ann in anns:

            x, y, w, h = ann["bbox"]
            cls = self.cat_id_to_idx[ann["category_id"]]

            # normalize
            cx = (x + w/2) / img_info["width"]
            cy = (y + h/2) / img_info["height"]
            w  /= img_info["width"]
            h  /= img_info["height"]

            # choose scale by size
            if max(w, h) < 0.1:
                assign_soft_region(grid_80, 80, cx, cy, w, h, cls)
            else:
                assign_soft_region(grid_40, 40, cx, cy, w, h, cls)

        return image, grid_80, grid_40



# =========================================================
# TRAINING ON MINI COCO
# =========================================================

def main():

    print("Starting Mini COCO Training...")

    train_dataset = MiniCOCODataset(root="mini_coco", split="train")
    val_dataset   = MiniCOCODataset(root="mini_coco", split="val")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,      # if training is too slow, set to 0 for debugging
        pin_memory=True
    )
    print(f"Number of training samples: {len(train_dataset)}")
    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    print(f"Number of validation samples: {len(val_dataset)}\n")

    model = FullDetector(
        num_classes=train_dataset.num_classes
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=50,
        eta_min=1e-5
    )
    # print("Model, optimizer, and scheduler initialized.")
    # EMA
    ema_model = FullDetector(
        num_classes=train_dataset.num_classes
    ).to(device)

    ema_model.load_state_dict(model.state_dict())
    ema_model.eval()

    ema_decay = 0.999
    # print("EMA model initialized.")
    epochs = 30

    for epoch in range(epochs):

        model.train()
        total_loss = 0
        for imgs, t80, t40 in train_loader:

            imgs = imgs.to(device, non_blocking=True)
            t80  = t80.to(device, non_blocking=True)
            t40  = t40.to(device, non_blocking=True)

            preds = model(imgs)

            use_ciou = epoch >= 10
            loss = detection_loss(preds, t80, t40, use_ciou)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            # print(f"Batch Loss: {loss.item():.4f}")
            # EMA update
            with torch.no_grad():
                for ema_p, model_p in zip(
                    ema_model.parameters(),
                    model.parameters()
                ):
                    ema_p.data.mul_(ema_decay).add_(
                        model_p.data,
                        alpha=1 - ema_decay
                    )
            # print(f"EMA updated for epoch {epoch+1}.")
            total_loss += loss.item()

        scheduler.step()
        print(f"Epoch {epoch+1} completed. Total Loss: {total_loss:.4f}")
        val_ap, val_p, val_r, val_f1 = evaluate_metrics(ema_model,val_loader,device)
    
        print(f"Epoch {epoch+1} | mAP@0.5: {val_ap:.4f} | P: {val_p:.4f} | R: {val_r:.4f} | F1: {val_f1:.4f}\n")



if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()


"""
##evaluate for full pipeline

def benchmark_model(model, device, full_pipeline=True, runs=100):

    print("\n========================================")
    print(f"Benchmark Device: {device}")
    print("Mode:", "Full Pipeline (Forward+Decode+NMS)" if full_pipeline else "Forward Only")

    model = model.to(device)
    model.eval()
    torch.set_grad_enabled(False)

    if device == "cpu":
        torch.set_num_threads(os.cpu_count())

    x = torch.randn(1, 3, 320, 320).to(device)

    # ---- Warmup ----
    for _ in range(20):
        preds = model(x)
        if full_pipeline:
            _ = decode_full(preds)

    if device == "cuda":
        torch.cuda.synchronize()

    # ---- Measure ----
    start = time.perf_counter_ns()

    for _ in range(runs):
        preds = model(x)
        if full_pipeline:
            _ = decode_full(preds)

    if device == "cuda":
        torch.cuda.synchronize()

    end = time.perf_counter_ns()

    total_time_ms = (end - start) / 1e6
    per_forward_ms = total_time_ms / runs
    fps = 1000.0 / per_forward_ms

    total_params = sum(p.numel() for p in model.parameters())

    print(f"Total Parameters : {total_params:,}")
    print(f"Total Time       : {total_time_ms:.3f} ms")
    print(f"Per Forward      : {per_forward_ms:.3f} ms")
    print(f"FPS              : {fps:.2f}")
    print("========================================\n")


model = FullDetector(num_classes=1)

# CPU
benchmark_model(model, "cpu", full_pipeline=False, runs=50)
benchmark_model(model, "cpu", full_pipeline=True, runs=50)

# GPU
if torch.cuda.is_available():
    benchmark_model(model, "cuda", full_pipeline=False, runs=100)
    benchmark_model(model, "cuda", full_pipeline=True, runs=100)
"""
"""
### evalution testing

model = FullDetector(num_classes=10).to(device)
x = torch.randn(1,3,320,320).to(device)
out = model(x)
print(out.shape)

model = HybridBackbone().to(device)
x = torch.randn(1,3,320,320).to(device)

feat_80, feat_40 = model(x)

print(feat_80.shape)
print(feat_40.shape)

feat_40.mean().backward()

torch.cuda.synchronize()
start = time.perf_counter_ns()

for _ in range(100):
    feat_80, feat_40 = model(x)

torch.cuda.synchronize()
end = time.perf_counter_ns()

time_taken = (end - start) / 1e6 # convert to milliseconds

print(f"Total time : {time_taken} ms")
print(f"Per forward : {time_taken/100} ms")

print(f"FPS : {int(1000.0 / (time_taken/100))}fps")

total_params = sum(p.numel() for p in model.parameters())
print("Total params:", total_params)
"""

"""
model = ScratchBackbone().to(device)

x = torch.randn(1, 3, 320, 320).to(device)

feat_80, feat_40 = model(x)

print("feat_80 shape:", feat_80.shape)
print("feat_40 shape:", feat_40.shape)

feat_40.mean().backward()


start = time.time()
for _ in range(100):
    feat_80, feat_40 = model(x)
torch.cuda.synchronize()
print("Time:", time.time() - start)

total_params = sum(p.numel() for p in model.parameters())
print("Total params:", total_params)
"""



