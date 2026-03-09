import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.ops import nms, box_iou
from PIL import Image
import json, os, math
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# =========================================================
# 1️ LOCAL 6x6 COSINE ATTENTION (Vectorized)


class LocalCosineAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, x):
        B,C,H,W = x.shape

        # Extract 6x6 patches
        patches = F.unfold(x, kernel_size=5, padding=2)
        patches = patches.view(B, C, 25, H*W)  # (B,C,36,N)

        center = x.view(B,C,1,H*W)             # (B,C,1,N)

        # Cosine similarity
        dot = (patches * center).sum(dim=1)
        norm = (
            torch.norm(patches, dim=1) *
            torch.norm(center, dim=1)
        ) + 1e-6

        sim = dot / norm
        attn = torch.softmax(sim, dim=1)

        out = (patches * attn.unsqueeze(1)).sum(dim=2)
        out = out.view(B,C,H,W)

        return x + out


# =========================================================
# 2️ GLOBAL 10x10 ATTENTION


class GlobalAttention(nn.Module):
    def __init__(self, channels, d=32):
        super().__init__()
        self.q = nn.Linear(channels, d)
        self.k = nn.Linear(channels, d)
        self.v = nn.Linear(channels, d)
        self.proj = nn.Linear(d, channels)

    def forward(self, x):
        B,C,H,W = x.shape

        pooled = F.avg_pool2d(x,4)
        tokens = pooled.flatten(2).permute(0,2,1)

        Q = self.q(tokens)
        K = self.k(tokens)
        V = self.v(tokens)

        attn = torch.softmax(Q @ K.transpose(-2,-1)/math.sqrt(Q.shape[-1]),dim=-1)
        out = attn @ V
        out = self.proj(out)

        out = out.permute(0,2,1).reshape(B,C,10,10)
        out = F.interpolate(out,size=(H,W),mode='nearest')

        return x + out


# =========================================================
# 3️ DETECTOR


class Detector(nn.Module):
    def __init__(self,num_classes):
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Conv2d(3,32,3,2,1), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32,64,3,2,1), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Conv2d(64,64,3,2,1), nn.BatchNorm2d(64), nn.SiLU()
        )

        self.local = LocalCosineAttention(64)
        self.global_attn = GlobalAttention(64)

        self.refine = nn.Sequential(
            nn.Conv2d(64,64,3,1,1,groups=64),
            nn.Conv2d(64,128,1),
            nn.BatchNorm2d(128),
            nn.SiLU()
        )

        self.head = nn.Conv2d(128, 4+1+num_classes, 1)

    def forward(self,x):
        x = self.backbone(x)

        # Parallel hybrid
        x_local = self.local(x)
        x_global = self.global_attn(x)
        x = x + x_local + x_global

        x = self.refine(x)
        return self.head(x)


# =========================================================
# 4️ DATASET + PROPER TARGET ASSIGNMENT


class MiniCOCO(Dataset):
    def __init__(self, root, split):
        self.img_dir = os.path.join(root, split)
        self.ann_file = os.path.join(root,"annotations",f"instances_{split}.json")

        with open(self.ann_file) as f:
            coco = json.load(f)

        self.images = coco["images"]
        self.annotations = coco["annotations"]

        self.cat_id_to_idx = {}
        for idx, cat in enumerate(coco["categories"]):
            self.cat_id_to_idx[cat["id"]] = idx

        self.num_classes = len(coco["categories"])

        self.transform = transforms.Compose([
            transforms.Resize((320,320)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self,idx):
        img_info = self.images[idx]
        img_path = os.path.join(self.img_dir,img_info["file_name"])

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        target = torch.zeros((40,40,5+self.num_classes))

        for ann in self.annotations:
            if ann["image_id"]==img_info["id"]:
                x,y,w,h = ann["bbox"]
                cls = self.cat_id_to_idx[ann["category_id"]]

                cx = (x+w/2)/img_info["width"]
                cy = (y+h/2)/img_info["height"]
                w/=img_info["width"]
                h/=img_info["height"]

                gx=int(cx*40)
                gy=int(cy*40)

                target[gy,gx,0:4]=torch.tensor([cx,cy,w,h])
                target[gy,gx,4]=1
                target[gy,gx,5+cls]=1

        return image,target


# =========================================================
# 5️ CIoU LOSS


def ciou_loss(pred_boxes, target_boxes):

    # Convert (cx,cy,w,h) → (x1,y1,x2,y2)
    px,py,pw,ph = pred_boxes[...,0], pred_boxes[...,1], pred_boxes[...,2], pred_boxes[...,3]
    tx,ty,tw,th = target_boxes[...,0], target_boxes[...,1], target_boxes[...,2], target_boxes[...,3]

    px1 = px - pw/2
    py1 = py - ph/2
    px2 = px + pw/2
    py2 = py + ph/2

    tx1 = tx - tw/2
    ty1 = ty - th/2
    tx2 = tx + tw/2
    ty2 = ty + th/2

    # IoU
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

    # center distance
    center_dist = (px - tx)**2 + (py - ty)**2

    # enclosing box
    enc_x1 = torch.min(px1, tx1)
    enc_y1 = torch.min(py1, ty1)
    enc_x2 = torch.max(px2, tx2)
    enc_y2 = torch.max(py2, ty2)

    enc_diag = (enc_x2 - enc_x1)**2 + (enc_y2 - enc_y1)**2 + 1e-7

    # aspect ratio term
    # aspect ratio term (stable version)
    atan_diff = torch.atan(tw / (th + 1e-7)) - torch.atan(pw / (ph + 1e-7))
    v = (4.0 / (math.pi ** 2)) * (atan_diff ** 2)

    alpha = v / (1 - iou + v + 1e-7)

    ciou = iou - (center_dist / enc_diag) - alpha * v

    return 1 - ciou.mean()


def detection_loss(pred, target):

    pred = pred.permute(0,2,3,1)

    obj_mask = target[...,4] == 1

    # Only compute box loss where object exists
    if obj_mask.sum() > 0:
        box_loss = ciou_loss(
            pred[..., :4][obj_mask],
            target[..., :4][obj_mask]
        )
    else:
        box_loss = torch.tensor(0.0, device=pred.device)

    obj_loss = F.binary_cross_entropy_with_logits(
        pred[...,4], target[...,4]
    )

    cls_loss = F.binary_cross_entropy_with_logits(
        pred[...,5:], target[...,5:]
    )

    return box_loss + obj_loss + cls_loss

def compute_iou(box1, box2):
    x1 = torch.max(box1[0], box2[0])
    y1 = torch.max(box1[1], box2[1])
    x2 = torch.min(box1[2], box2[2])
    y2 = torch.min(box1[3], box2[3])

    inter = torch.clamp(x2-x1,min=0) * torch.clamp(y2-y1,min=0)

    area1 = (box1[2]-box1[0])*(box1[3]-box1[1])
    area2 = (box2[2]-box2[0])*(box2[3]-box2[1])

    return inter / (area1 + area2 - inter + 1e-6)

def decode(pred, conf_thres=0.3):

    device = pred.device
    B, C, H, W = pred.shape
    pred = pred.permute(0, 2, 3, 1)

    boxes_all = []
    scores_all = []
    labels_all = []

    for b in range(B):

        boxes = []
        scores = []
        labels = []

        for i in range(H):
            for j in range(W):

                cell = pred[b, i, j]

                obj = torch.sigmoid(cell[4])
                if obj < conf_thres:
                    continue

                cx = (j + torch.sigmoid(cell[0])) / W
                cy = (i + torch.sigmoid(cell[1])) / H
                w  = torch.exp(cell[2])
                h  = torch.exp(cell[3])

                x1 = cx - w/2
                y1 = cy - h/2
                x2 = cx + w/2
                y2 = cy + h/2

                cls_probs = torch.sigmoid(cell[5:])
                cls = torch.argmax(cls_probs)
                score = obj * cls_probs[cls]

                boxes.append(torch.stack([x1, y1, x2, y2]))
                scores.append(score)
                labels.append(cls)

        if len(boxes) == 0:
            boxes_all.append(torch.zeros((0,4), device=device))
            scores_all.append(torch.zeros((0,), device=device))
            labels_all.append(torch.zeros((0,), device=device))
            continue

        boxes = torch.stack(boxes).to(device)
        scores = torch.stack(scores).to(device)
        labels = torch.stack(labels).to(device)

        keep = nms(boxes, scores, 0.5)

        boxes_all.append(boxes[keep])
        scores_all.append(scores[keep])
        labels_all.append(labels[keep])

    return boxes_all, scores_all, labels_all

def evaluate_map(model, dataloader, num_classes):

    model.eval()
    all_ap = []

    with torch.no_grad():

        for cls_id in range(num_classes):

            scores = []
            tp_list = []
            fp_list = []
            total_gt = 0

            for imgs, targets in dataloader:

                imgs = imgs.to(device)
                preds = model(imgs)

                # Decode predictions
                boxes_batch, scores_batch, labels_batch = decode(preds)

                boxes = boxes_batch[0]
                scores_pred = scores_batch[0]
                labels = labels_batch[0]

                # ===== Extract GT from grid =====
                gt_grid = targets[0]   # (40,40,5+C)
                H, W, _ = gt_grid.shape

                gt_boxes = []
                gt_labels = []

                for i in range(H):
                    for j in range(W):
                        if gt_grid[i, j, 4] == 1:

                            cx, cy, w, h = gt_grid[i, j, :4]
                            gt_cls = torch.argmax(
                                gt_grid[i, j, 5:]
                            ).item()

                            x1 = cx - w / 2
                            y1 = cy - h / 2
                            x2 = cx + w / 2
                            y2 = cy + h / 2

                            gt_boxes.append(
    torch.stack([x1, y1, x2, y2]).to(device)
)
                            gt_labels.append(gt_cls)

                if len(gt_boxes) == 0:
                    continue

                total_gt += sum([1 for l in gt_labels if l == cls_id])

                if len(boxes) == 0:
                    continue

                matched_gt = set()

                # ===== Compare predictions =====
                for i, box in enumerate(boxes):

                    if labels[i].item() != cls_id:
                        continue

                    best_iou = 0
                    best_gt_index = -1

                    for j, gt_box in enumerate(gt_boxes):

                        if gt_labels[j] != cls_id:
                            continue

                        if j in matched_gt:
                            continue

                        iou = compute_iou(box, gt_box)

                        if iou > best_iou:
                            best_iou = iou
                            best_gt_index = j

                    scores.append(scores_pred[i].item())

                    if best_iou >= 0.5:
                        tp_list.append(1)
                        fp_list.append(0)
                        matched_gt.add(best_gt_index)
                    else:
                        tp_list.append(0)
                        fp_list.append(1)

            if total_gt == 0 or len(scores) == 0:
                continue

            # ===== Compute Precision-Recall Curve =====
            scores = np.array(scores)
            tp_list = np.array(tp_list)
            fp_list = np.array(fp_list)

            sorted_idx = np.argsort(-scores)

            tp_sorted = tp_list[sorted_idx]
            fp_sorted = fp_list[sorted_idx]

            tp_cum = np.cumsum(tp_sorted)
            fp_cum = np.cumsum(fp_sorted)

            recalls = tp_cum / (total_gt + 1e-6)
            precisions = tp_cum / (tp_cum + fp_cum + 1e-6)

            ap = np.trapezoid(precisions, recalls)
            all_ap.append(ap)

    if len(all_ap) == 0:
        return 0.0

    return float(np.mean(all_ap))
# =========================================================
# 6 TRAIN


root="mini_coco"

train_set = MiniCOCO(root,"train")
val_set   = MiniCOCO(root,"val")

train_loader = DataLoader(train_set,batch_size=4,shuffle=True)
val_loader   = DataLoader(val_set,batch_size=4)

model = Detector(train_set.num_classes).to(device)
optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)

best_map = 0

for epoch in range(50):

    model.train()
    total_loss=0

    for imgs,targets in train_loader:
        imgs,targets = imgs.to(device),targets.to(device)

        preds = model(imgs)
        loss = detection_loss(preds,targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss+=loss.item()

    model.eval()
    val_loss=0

    with torch.no_grad():
        for imgs,targets in val_loader:
            imgs,targets=imgs.to(device),targets.to(device)
            preds=model(imgs)
            val_loss+=detection_loss(preds,targets).item()

    val_loss/=len(val_loader)
    print(f"Epoch {epoch} | Train {total_loss:.4f} | Val {val_loss:.4f}")

    map50 = evaluate_map(model, val_loader, train_set.num_classes)
    print(f"Epoch {epoch} | mAP@0.5 {map50:.4f}")

    if map50 > best_map:
        best_map = map50
        torch.save(model.state_dict(),"best_model.pt")
        print("Saved best model based on mAP")

print("Training Complete")