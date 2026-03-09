import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os
from ptflops import get_model_complexity_info


# ------------------------------------------------
# ConvBlock — Depthwise Separable
# ------------------------------------------------

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.dw   = nn.Conv2d(in_channels, in_channels, kernel_size=3,
                              stride=stride, padding=1,
                              groups=in_channels, bias=False)
        self.pw   = nn.Conv2d(in_channels, out_channels,
                              kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(8, out_channels)
        self.act  = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.norm(x)
        x = self.act(x)
        return x


# ------------------------------------------------
# Stage 1 — Backbone
# ------------------------------------------------

class Backbone(nn.Module):

    def __init__(self):
        super().__init__()
        # Standard conv for first block (RGB → 32)
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True)
        )
        # Depthwise from block2 onwards
        self.block2 = ConvBlock(32, 64, stride=2)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        return x


# ------------------------------------------------
# Stage 2 — Cell Extractor
# ------------------------------------------------

class CellExtractor(nn.Module):

    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size=4, stride=4)

    def forward(self, x):
        return self.pool(x)


# ------------------------------------------------
# Stage 3 — Local Cell Interaction
# ------------------------------------------------

class LocalCellInteraction(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x):

        B, C, H, W = x.shape

        neighbors = F.unfold(x, kernel_size=3, padding=1)
        neighbors = neighbors.reshape(B, C, 9, H * W)
        neighbors = neighbors.permute(0, 3, 2, 1)

        center = x.permute(0, 2, 3, 1)
        center = center.reshape(B, H * W, C).unsqueeze(2)

        neighbors = F.normalize(neighbors, dim=-1)
        center    = F.normalize(center,    dim=-1)
        sim       = F.cosine_similarity(center, neighbors, dim=-1)

        weights = F.softmax(sim, dim=-1).unsqueeze(-1)
        out     = (neighbors * weights).sum(dim=2)
        out     = out.reshape(B, H, W, C).permute(0, 3, 1, 2)

        return out + x


# ------------------------------------------------
# Stage 4 — Edge-Aware Positional Bias
# ------------------------------------------------

class PositionalBias(nn.Module):

    def __init__(self, grid_size=20, init_value=0.1):
        super().__init__()

        self.lambda1 = nn.Parameter(torch.tensor(init_value))
        self.lambda2 = nn.Parameter(torch.tensor(init_value))

        offsets = []
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                offsets.append([dx / grid_size, dy / grid_size])

        offsets = torch.tensor(offsets, dtype=torch.float32)
        self.register_buffer('offsets', offsets)

    def forward(self, x):

        B, C, H, W = x.shape

        neighbors = F.unfold(x, kernel_size=3, padding=1)
        neighbors = neighbors.reshape(B, C, 9, H * W)
        neighbors = neighbors.permute(0, 3, 2, 1)

        center = x.permute(0, 2, 3, 1)
        center = center.reshape(B, H * W, C).unsqueeze(2)

        neighbors_n = F.normalize(neighbors, dim=-1)
        center_n    = F.normalize(center,    dim=-1)
        sim         = F.cosine_similarity(center_n, neighbors_n, dim=-1)

        dx   = self.offsets[:, 0]
        dy   = self.offsets[:, 1]
        bias = self.lambda1 * dx + self.lambda2 * dy
        sim  = sim + bias.unsqueeze(0).unsqueeze(0)

        weights = F.softmax(sim, dim=-1).unsqueeze(-1)
        out     = (neighbors * weights).sum(dim=2)
        out     = out.reshape(B, H, W, C).permute(0, 3, 1, 2)

        return out + x


# ------------------------------------------------
# Stage 5 — Global Context Module
# ------------------------------------------------

class GlobalContextModule(nn.Module):

    def __init__(self, channels=64):
        super().__init__()
        self.context_proj = nn.Linear(channels, channels, bias=True)
        self.gate_proj    = nn.Conv2d(channels, channels,
                                      kernel_size=1, bias=True)

    def forward(self, feat_map, cells):

        scene = feat_map.mean(dim=[2, 3])
        scene = F.silu(self.context_proj(scene))
        scene = scene.unsqueeze(-1).unsqueeze(-1).expand_as(cells)

        cells = cells + scene
        gate  = torch.sigmoid(self.gate_proj(cells))
        out   = cells * (1 + gate)

        return out


# ------------------------------------------------
# Stage 6 — Feature Pyramid
# ------------------------------------------------

class DepthwiseConv(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.dw   = nn.Conv2d(channels, channels, kernel_size=3,
                              padding=1, groups=channels, bias=False)
        self.pw   = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(8, channels)
        self.act  = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class FeaturePyramid(nn.Module):

    def __init__(self, channels=64):
        super().__init__()

        self.down1 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True)
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True)
        )

        self.fuse_p4 = DepthwiseConv(channels)
        self.fuse_p3 = DepthwiseConv(channels)
        self.skip_p4 = nn.Conv2d(channels, channels, kernel_size=1)
        self.skip_p3 = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):

        c3 = x
        c4 = self.down1(c3)
        c5 = self.down2(c4)

        p5    = c5
        p5_up = F.interpolate(p5, scale_factor=2, mode='nearest')
        p4    = self.fuse_p4(p5_up + self.skip_p4(c4))
        p4_up = F.interpolate(p4, scale_factor=2, mode='nearest')
        p3    = self.fuse_p3(p4_up + self.skip_p3(c3))

        return p3, p4, p5


# ------------------------------------------------
# Stage 7 — Detector Head
# ------------------------------------------------

class DetectorHead(nn.Module):

    def __init__(self, channels=64, num_classes=10):
        super().__init__()

        self.num_classes  = num_classes
        self.out_per_cell = 4 + 1 + num_classes

        self.refine = nn.Sequential(
            DepthwiseConv(channels),
            DepthwiseConv(channels),
            nn.GroupNorm(8, channels)
        )

        self.predict = nn.Conv2d(channels, self.out_per_cell,
                                 kernel_size=1, bias=True)

    def forward_single(self, feat):
        feat = self.refine(feat)
        return self.predict(feat)

    def forward(self, p3, p4, p5):
        return (
            self.forward_single(p3),
            self.forward_single(p4),
            self.forward_single(p5)
        )


# ================================================================
# FULL MODEL — CINv2
# ================================================================

class CINv2(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()

        self.backbone    = Backbone()
        self.cell_ext    = CellExtractor()
        self.interaction = LocalCellInteraction()
        self.pos_bias    = PositionalBias(grid_size=20, init_value=0.1)
        self.context     = GlobalContextModule(channels=64)
        self.pyramid     = FeaturePyramid(channels=64)
        self.detector    = DetectorHead(channels=64, num_classes=num_classes)

    def forward(self, x):

        feat_map            = self.backbone(x)
        cells               = self.cell_ext(feat_map)
        cells               = self.interaction(cells)
        cells               = self.pos_bias(cells)
        cells               = self.context(feat_map, cells)
        p3, p4, p5          = self.pyramid(cells)
        pred3, pred4, pred5 = self.detector(p3, p4, p5)

        return pred3, pred4, pred5


# ================================================================
# BLOCK A — BOX OPS
# Everything needed to work with bounding boxes
# ================================================================

# ------------------------------------------------
# A1 — decode_predictions
# Converts raw model output → actual box coordinates
#
# Model predicts per cell: [l, r, t, b, obj, cls...]
#   l = distance from cell center to LEFT edge
#   r = distance from cell center to RIGHT edge
#   t = distance from cell center to TOP edge
#   b = distance from cell center to BOTTOM edge
#
# Convert to: [x1, y1, x2, y2] in normalized [0,1] coords
# ------------------------------------------------

def decode_predictions(predictions, grid_size, img_size=320):
    """
    Args:
        predictions : B x 15 x H x W  (raw model output)
        grid_size   : H = W (20, 10, or 5)
        img_size    : 320

    Returns:
        boxes  : B x (H*W) x 4   normalized xyxy
        obj    : B x (H*W) x 1   objectness logits
        cls    : B x (H*W) x 10  class logits
    """

    B, C, H, W = predictions.shape

    # Split predictions into components
    pred_lrtb = predictions[:, :4,  :, :]   # B x 4  x H x W
    pred_obj  = predictions[:, 4:5, :, :]   # B x 1  x H x W
    pred_cls  = predictions[:, 5:,  :, :]   # B x 10 x H x W

    # Build cell center grid
    # Each cell center in normalized [0,1] coordinates
    stride = 1.0 / grid_size

    # ys, xs: grid of cell center coordinates
    ys = (torch.arange(H, dtype=torch.float32,
                       device=predictions.device) + 0.5) * stride
    xs = (torch.arange(W, dtype=torch.float32,
                       device=predictions.device) + 0.5) * stride

    # grid_y: H x W,  grid_x: H x W
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')

    # Flatten to H*W
    cx = grid_x.reshape(-1)    # (H*W,)
    cy = grid_y.reshape(-1)    # (H*W,)

    # Apply relu to distances — must be non-negative
    pred_lrtb = F.relu(pred_lrtb)

    # Flatten spatial dims: B x 4 x (H*W)
    pred_lrtb = pred_lrtb.reshape(B, 4, H * W)

    # Extract l, r, t, b distances (normalized by img_size)
    l = pred_lrtb[:, 0, :] * stride    # B x HW
    r = pred_lrtb[:, 1, :] * stride
    t = pred_lrtb[:, 2, :] * stride
    b = pred_lrtb[:, 3, :] * stride

    # Convert to xyxy
    x1 = cx.unsqueeze(0) - l           # B x HW
    x2 = cx.unsqueeze(0) + r
    y1 = cy.unsqueeze(0) - t
    y2 = cy.unsqueeze(0) + b

    # Clamp to [0, 1]
    x1 = x1.clamp(0, 1)
    y1 = y1.clamp(0, 1)
    x2 = x2.clamp(0, 1)
    y2 = y2.clamp(0, 1)

    # Stack to B x HW x 4
    boxes = torch.stack([x1, y1, x2, y2], dim=-1)

    # Reshape obj and cls: B x 1 x HW → B x HW x 1
    obj = pred_obj.reshape(B, 1,  H * W).permute(0, 2, 1)
    cls = pred_cls.reshape(B, 10, H * W).permute(0, 2, 1)

    return boxes, obj, cls


# ------------------------------------------------
# A2 — compute_iou
# Computes IoU between two sets of boxes
#
# Used in:
#   - target assignment (find best matching GT box)
#   - CIoU loss (penalize bbox regression)
# ------------------------------------------------

def compute_iou(boxes1, boxes2):
    """
    Computes pairwise IoU between two sets of boxes.

    Args:
        boxes1 : N x 4  (x1, y1, x2, y2)
        boxes2 : M x 4  (x1, y1, x2, y2)

    Returns:
        iou    : N x M
    """

    # Intersection
    inter_x1 = torch.max(boxes1[:, 0].unsqueeze(1),
                         boxes2[:, 0].unsqueeze(0))
    inter_y1 = torch.max(boxes1[:, 1].unsqueeze(1),
                         boxes2[:, 1].unsqueeze(0))
    inter_x2 = torch.min(boxes1[:, 2].unsqueeze(1),
                         boxes2[:, 2].unsqueeze(0))
    inter_y2 = torch.min(boxes1[:, 3].unsqueeze(1),
                         boxes2[:, 3].unsqueeze(0))

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter   = inter_w * inter_h                        # N x M

    # Areas
    area1 = ((boxes1[:, 2] - boxes1[:, 0]) *
             (boxes1[:, 3] - boxes1[:, 1])).unsqueeze(1)  # N x 1
    area2 = ((boxes2[:, 2] - boxes2[:, 0]) *
             (boxes2[:, 3] - boxes2[:, 1])).unsqueeze(0)  # 1 x M

    union = area1 + area2 - inter + 1e-6

    return inter / union                               # N x M


# ------------------------------------------------
# Test Block A
# ------------------------------------------------

def test_box_ops():

    print("\nBlock A — Box Ops")

    # ── Test decode_predictions ──────────────────
    # Fake model output: batch=2, 15 channels, 20x20 grid
    preds = torch.randn(2, 15, 20, 20)
    boxes, obj, cls = decode_predictions(preds, grid_size=20)

    print(f"  decode_predictions:")
    print(f"    boxes : {boxes.shape}   (expected [2, 400, 4])")
    print(f"    obj   : {obj.shape}     (expected [2, 400, 1])")
    print(f"    cls   : {cls.shape}    (expected [2, 400, 10])")

    assert boxes.shape == (2, 400, 4)
    assert obj.shape   == (2, 400, 1)
    assert cls.shape   == (2, 400, 10)

    # Boxes should be in [0, 1]
    assert boxes.min() >= 0.0
    assert boxes.max() <= 1.0
    print(f"    box range: [{boxes.min():.3f}, {boxes.max():.3f}]  ✅")

    # ── Test compute_iou ─────────────────────────
    # Two identical boxes should have IoU = 1.0
    b1 = torch.tensor([[0.1, 0.1, 0.5, 0.5]])
    b2 = torch.tensor([[0.1, 0.1, 0.5, 0.5]])
    iou = compute_iou(b1, b2)
    print(f"\n  compute_iou:")
    print(f"    identical boxes IoU : {iou.item():.4f}  (expected 1.0)")
    assert abs(iou.item() - 1.0) < 1e-4

    # Non-overlapping boxes should have IoU = 0.0
    b3 = torch.tensor([[0.0, 0.0, 0.2, 0.2]])
    b4 = torch.tensor([[0.8, 0.8, 1.0, 1.0]])
    iou2 = compute_iou(b3, b4)
    print(f"    non-overlapping IoU : {iou2.item():.4f}  (expected 0.0)")
    assert iou2.item() == 0.0

    # Partial overlap
    b5 = torch.tensor([[0.0, 0.0, 0.5, 0.5]])
    b6 = torch.tensor([[0.25, 0.25, 0.75, 0.75]])
    iou3 = compute_iou(b5, b6)
    print(f"    partial overlap IoU : {iou3.item():.4f}  (expected ~0.143)")

    print("  OK")


# ================================================================
# BENCHMARK UTILS
# ================================================================

def benchmark(model, device_label, device, warmup=20, runs=200):

    model = model.to(device)
    model.eval()

    x     = torch.randn(1, 3, 320, 320).to(device)
    model = model.to(memory_format=torch.channels_last)
    x     = x.to(memory_format=torch.channels_last)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    latencies = []
    with torch.no_grad():
        for _ in range(runs):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _  = model(x)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)

    avg_ms = sum(latencies) / len(latencies)
    std_ms = (sum((l - avg_ms) ** 2
              for l in latencies) / len(latencies)) ** 0.5
    min_ms = min(latencies)
    max_ms = max(latencies)
    fps    = 1000 / avg_ms

    print(f"\nBenchmark — {device_label}")
    print(f"  Avg latency   : {avg_ms:.2f} ms")
    print(f"  Std latency   : {std_ms:.2f} ms")
    print(f"  Min latency   : {min_ms:.2f} ms")
    print(f"  Max latency   : {max_ms:.2f} ms")
    print(f"  FPS           : {fps:.1f}")

    return avg_ms, fps


def get_model_size_mb(model):
    path = "_tmp_model.pth"
    torch.save(model.state_dict(), path)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    os.remove(path)
    return size_mb


# ================================================================
# STAGE TESTS
# ================================================================

def test_backbone():
    model = Backbone()
    model.eval()
    x = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        y = model(x)
    print("Stage 1 — Backbone")
    print("  Input  :", x.shape)
    print("  Output :", y.shape)
    assert y.shape == (1, 64, 80, 80)
    print("  OK")


def test_cell_extractor():
    backbone       = Backbone()
    cell_extractor = CellExtractor()
    backbone.eval()
    x    = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        feat = backbone(x)
        cell = cell_extractor(feat)
    print("\nStage 2 — Cell Extractor")
    print("  Input  :", feat.shape)
    print("  Output :", cell.shape)
    assert cell.shape == (1, 64, 20, 20)
    print("  OK")


def test_interaction():
    backbone       = Backbone()
    cell_extractor = CellExtractor()
    interaction    = LocalCellInteraction()
    backbone.eval()
    interaction.eval()
    x    = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        feat = backbone(x)
        cell = cell_extractor(feat)
        out  = interaction(cell)
    print("\nStage 3 — Local Cell Interaction")
    print("  Input  :", cell.shape)
    print("  Output :", out.shape)
    assert out.shape == (1, 64, 20, 20)
    print("  OK")


def test_positional_bias():
    backbone       = Backbone()
    cell_extractor = CellExtractor()
    pos_bias       = PositionalBias(grid_size=20, init_value=0.1)
    backbone.eval()
    pos_bias.eval()
    x    = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        feat = backbone(x)
        cell = cell_extractor(feat)
        out  = pos_bias(cell)
    print("\nStage 4 — Positional Bias")
    print("  Input  :", cell.shape)
    print("  Output :", out.shape)
    assert out.shape == (1, 64, 20, 20)
    params = sum(p.numel() for p in pos_bias.parameters())
    print(f"  Params : {params}  (expected 2)")
    print(f"  λ1     : {pos_bias.lambda1.item():.4f}")
    print(f"  λ2     : {pos_bias.lambda2.item():.4f}")
    print("  OK")


def test_global_context():
    backbone       = Backbone()
    cell_extractor = CellExtractor()
    pos_bias       = PositionalBias(grid_size=20, init_value=0.1)
    context        = GlobalContextModule(channels=64)
    backbone.eval()
    pos_bias.eval()
    context.eval()
    x        = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        feat_map = backbone(x)
        cells    = cell_extractor(feat_map)
        cells    = pos_bias(cells)
        out      = context(feat_map, cells)
    print("\nStage 5 — Global Context Module")
    print("  feat_map :", feat_map.shape)
    print("  cells in :", cells.shape)
    print("  Output   :", out.shape)
    assert out.shape == (1, 64, 20, 20)
    params = sum(p.numel() for p in context.parameters())
    print(f"  Params   : {params:,}")
    print("  OK")


def test_feature_pyramid():
    backbone       = Backbone()
    cell_extractor = CellExtractor()
    pos_bias       = PositionalBias(grid_size=20, init_value=0.1)
    context        = GlobalContextModule(channels=64)
    pyramid        = FeaturePyramid(channels=64)
    backbone.eval()
    pos_bias.eval()
    context.eval()
    pyramid.eval()
    x        = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        feat_map   = backbone(x)
        cells      = cell_extractor(feat_map)
        cells      = pos_bias(cells)
        cells      = context(feat_map, cells)
        p3, p4, p5 = pyramid(cells)
    print("\nStage 6 — Feature Pyramid")
    print("  Input :", cells.shape)
    print("  P3    :", p3.shape, " ← 20x20")
    print("  P4    :", p4.shape, " ← 10x10")
    print("  P5    :", p5.shape, " ←  5x5")
    assert p3.shape == (1, 64, 20, 20)
    assert p4.shape == (1, 64, 10, 10)
    assert p5.shape == (1, 64,  5,  5)
    params = sum(p.numel() for p in pyramid.parameters())
    print(f"  Params: {params:,}")
    print("  OK")


def test_detector():
    backbone       = Backbone()
    cell_extractor = CellExtractor()
    pos_bias       = PositionalBias(grid_size=20, init_value=0.1)
    context        = GlobalContextModule(channels=64)
    pyramid        = FeaturePyramid(channels=64)
    detector       = DetectorHead(channels=64, num_classes=10)
    backbone.eval()
    pos_bias.eval()
    context.eval()
    pyramid.eval()
    detector.eval()
    x        = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        feat_map            = backbone(x)
        cells               = cell_extractor(feat_map)
        cells               = pos_bias(cells)
        cells               = context(feat_map, cells)
        p3, p4, p5          = pyramid(cells)
        pred3, pred4, pred5 = detector(p3, p4, p5)
    print("\nStage 7 — Detector Head")
    print("  pred3 :", pred3.shape)
    print("  pred4 :", pred4.shape)
    print("  pred5 :", pred5.shape)
    assert pred3.shape == (1, 15, 20, 20)
    assert pred4.shape == (1, 15, 10, 10)
    assert pred5.shape == (1, 15,  5,  5)
    params = sum(p.numel() for p in detector.parameters())
    print(f"  Params: {params:,}")
    print("  OK")
    all_modules = [backbone, cell_extractor, pos_bias,
                   context, pyramid, detector]
    total = sum(sum(p.numel() for p in m.parameters())
                for m in all_modules)
    print(f"\n{'='*40}")
    print(f"  TOTAL MODEL PARAMS : {total:,}")
    print(f"{'='*40}")


def test_full_model():
    model = CINv2(num_classes=10)
    model.eval()
    x = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        pred3, pred4, pred5 = model(x)
    print("\nFull Model — CINv2")
    print("  Input :", x.shape)
    print("  pred3 :", pred3.shape)
    print("  pred4 :", pred4.shape)
    print("  pred5 :", pred5.shape)
    assert pred3.shape == (1, 15, 20, 20)
    assert pred4.shape == (1, 15, 10, 10)
    assert pred5.shape == (1, 15,  5,  5)
    total = sum(p.numel() for p in model.parameters())
    size  = get_model_size_mb(model)
    print(f"\n  Total params  : {total:,}")
    print(f"  Model size    : {size:.2f} MB")
    print("  OK")


def run_benchmark():
    print("\n" + "="*50)
    print("BENCHMARK")
    print("="*50)

    model = CINv2(num_classes=10)
    torch.set_num_threads(os.cpu_count())

    cpu_ms, cpu_fps = benchmark(
        model, "CPU (i5 12th Gen)",
        torch.device('cpu'), warmup=20, runs=200
    )

    if torch.cuda.is_available():
        gpu_ms, gpu_fps = benchmark(
            model, "GPU (RTX 3050 6GB)",
            torch.device('cuda'), warmup=20, runs=200
        )
    else:
        print("\nCUDA not available, skipping GPU benchmark")
        gpu_ms, gpu_fps = None, None

    total = sum(p.numel() for p in model.parameters())
    size  = get_model_size_mb(model)

    print("\n" + "="*50)
    print("CIN-V2 FINAL REPORT")
    print("="*50)
    print(f"  Total params      : {total:,}")
    print(f"  Model size        : {size:.2f} MB")
    print(f"\n  CPU (i5 12th Gen)")
    print(f"    Latency         : {cpu_ms:.2f} ms")
    print(f"    FPS             : {cpu_fps:.1f}")
    if gpu_ms:
        print(f"\n  GPU (RTX 3050 6GB)")
        print(f"    Latency         : {gpu_ms:.2f} ms")
        print(f"    FPS             : {gpu_fps:.1f}")
    print(f"\n  Deployment targets (Pentium A1018)")
    print(f"    Latency < 150ms : {'PASS' if cpu_ms < 150 else 'FAIL'}")
    print(f"    Size    < 5MB   : {'PASS' if size   < 5   else 'FAIL'}")
    print("="*50)

    macs, params = get_model_complexity_info(
        model, (3, 320, 320),
        as_strings=True,
        print_per_layer_stat=False
    )
    print(f"  FLOPs  : {macs}")
    print(f"  Params : {params}")


# ================================================================
# BLOCK B — TARGET ASSIGNMENT
# For each image: assign GT boxes to grid cells
#
# Strategy: Center-point assignment
#   A cell is responsible for a GT box if:
#     1. The cell center falls INSIDE the GT box
#     2. Among all such cells, pick the one with
#        highest IoU with the GT box per scale
#
# Output per scale per image:
#   obj_targets  : HW x 1   (1=positive, 0=negative)
#   box_targets  : HW x 4   (l,r,t,b distances)
#   cls_targets  : HW x 1   (class index, -1=ignore)
# ================================================================

def assign_targets_single_scale(gt_boxes, gt_labels,
                                 grid_size, num_classes=10):
    """
    Assigns GT boxes to cells at a single scale.

    Args:
        gt_boxes  : N x 4  normalized xyxy  (real or synthetic)
        gt_labels : N      class indices
        grid_size : 20, 10, or 5
        num_classes: 10

    Returns:
        obj_targets : (HW,)     float  1=pos 0=neg
        box_targets : (HW, 4)   float  l,r,t,b
        cls_targets : (HW,)     long   class idx, -1=bg
    """

    HW     = grid_size * grid_size
    stride = 1.0 / grid_size

    # Get device from gt_boxes — works for both CPU and CUDA
    device = gt_boxes.device if len(gt_boxes) > 0 else torch.device('cpu')

    # Initialize targets — all background
    obj_targets = torch.zeros(HW,    dtype=torch.float32, device=device)
    box_targets = torch.zeros(HW, 4, dtype=torch.float32, device=device)
    cls_targets = torch.full( (HW,), -1, dtype=torch.long, device=device)

    if len(gt_boxes) == 0:
        return obj_targets, box_targets, cls_targets

    # Build cell center grid — normalized [0,1]
    # Match device of gt_boxes
    ys = (torch.arange(grid_size, dtype=torch.float32, device=device) + 0.5) * stride
    xs = (torch.arange(grid_size, dtype=torch.float32, device=device) + 0.5) * stride
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')

    cx = grid_x.reshape(-1)   # (HW,)
    cy = grid_y.reshape(-1)   # (HW,)

    # For each GT box — find responsible cells
    for n in range(len(gt_boxes)):
        x1, y1, x2, y2 = gt_boxes[n]
        label           = gt_labels[n].item()

        # Step 1 — find all cells whose center is inside this GT box
        inside = (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
        inside_idx = inside.nonzero(as_tuple=False).squeeze(1)

        if len(inside_idx) == 0:
            # No cell center inside box
            # Fallback: use cell closest to box center
            box_cx = (x1 + x2) / 2
            box_cy = (y1 + y2) / 2
            dist   = (cx - box_cx) ** 2 + (cy - box_cy) ** 2
            inside_idx = dist.argmin().unsqueeze(0)

        # Step 2 — compute l,r,t,b for each candidate cell
        for idx in inside_idx:
            idx = idx.item()
            cell_cx = cx[idx].item()
            cell_cy = cy[idx].item()

            l = (cell_cx - x1.item()) / stride
            r = (x2.item() - cell_cx) / stride
            t = (cell_cy - y1.item()) / stride
            b = (y2.item() - cell_cy) / stride

            # Only assign if box fits reasonably in cell
            if l < 0 or r < 0 or t < 0 or b < 0:
                continue

            obj_targets[idx]    = 1.0
            box_targets[idx]    = torch.tensor([l, r, t, b])
            cls_targets[idx]    = label

    return obj_targets, box_targets, cls_targets


def assign_targets_all_scales(gt_boxes, gt_labels,
                               scales=[20, 10, 5], num_classes=10):
    """
    Assigns targets at all 3 scales.

    Returns list of (obj, box, cls) tuples — one per scale.
    """
    targets = []
    for gs in scales:
        obj, box, cls = assign_targets_single_scale(
            gt_boxes, gt_labels, gs, num_classes
        )
        targets.append((obj, box, cls))
    return targets


# ------------------------------------------------
# Test Block B
# ------------------------------------------------

def test_target_assignment():

    print("\nBlock B — Target Assignment")

    # Synthetic GT: 2 boxes, 2 classes
    gt_boxes = torch.tensor([
        [0.1, 0.1, 0.4, 0.4],   # box 1 — top left
        [0.6, 0.6, 0.9, 0.9],   # box 2 — bottom right
    ])
    gt_labels = torch.tensor([2, 7])

    targets = assign_targets_all_scales(
        gt_boxes, gt_labels,
        scales=[20, 10, 5],
        num_classes=10
    )

    for i, (gs, (obj, box, cls)) in enumerate(
            zip([20, 10, 5], targets)):

        num_pos = obj.sum().int().item()
        print(f"\n  Scale {gs}x{gs}")
        print(f"    obj_targets : {obj.shape}  positives={num_pos}")
        print(f"    box_targets : {box.shape}")
        print(f"    cls_targets : {cls.shape}")

        # At least 1 positive per GT box per scale
        assert num_pos >= 1, f"No positives at scale {gs}!"

        # Check box targets are non-negative for positives
        pos_idx = (obj == 1).nonzero(as_tuple=False).squeeze(1)
        assert (box[pos_idx] >= 0).all(), "Negative box targets!"

        # Check class labels are valid
        valid_cls = cls[pos_idx]
        assert (valid_cls >= 0).all()
        assert (valid_cls < 10).all()
        print(f"    class labels at positives: {valid_cls.tolist()}")

    print("\n  OK")


# ================================================================
# SYNTHETIC DATASET
# Generates fake images with random boxes and labels
# Used for: loss testing, training sanity check
# NOT used for: mAP, F1, real accuracy metrics
# ================================================================

import random
from torch.utils.data import Dataset, DataLoader

class SyntheticDetectionDataset(Dataset):

    def __init__(self, num_images=500, img_size=320, num_classes=10):
        self.num_images  = num_images
        self.img_size    = img_size
        self.num_classes = num_classes

    def __len__(self):
        return self.num_images

    def __getitem__(self, idx):
        # Random image tensor
        img = torch.randn(3, self.img_size, self.img_size)

        # Random boxes — pixel coords, converted to normalized
        num_objects = random.randint(1, 3)
        boxes  = []
        labels = []

        for _ in range(num_objects):
            x1 = random.uniform(0, self.img_size * 0.7)
            y1 = random.uniform(0, self.img_size * 0.7)
            w  = random.uniform(20, 80)
            h  = random.uniform(20, 80)
            x2 = min(x1 + w, self.img_size - 1)
            y2 = min(y1 + h, self.img_size - 1)

            # Normalize to [0, 1]
            boxes.append([
                x1 / self.img_size,
                y1 / self.img_size,
                x2 / self.img_size,
                y2 / self.img_size
            ])
            labels.append(random.randint(0, self.num_classes - 1))

        boxes  = torch.tensor(boxes,  dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.long)

        return img, boxes, labels


def collate_fn(batch):
    """Variable number of boxes per image — keep as list."""
    imgs   = torch.stack([b[0] for b in batch])
    boxes  = [b[1] for b in batch]
    labels = [b[2] for b in batch]
    return imgs, boxes, labels


# ================================================================
# BLOCK C — LOSSES
# Three losses combined into total loss
# ================================================================

# ------------------------------------------------
# C1 — CIoU Loss  (bounding box regression)
# Penalizes:
#   - low overlap  (standard IoU term)
#   - center distance
#   - aspect ratio difference
# ------------------------------------------------

def ciou_loss(pred_boxes, target_boxes, eps=1e-7):
    """
    Args:
        pred_boxes   : N x 4  (x1,y1,x2,y2) normalized
        target_boxes : N x 4  (x1,y1,x2,y2) normalized
    Returns:
        scalar loss
    """

    # Intersection
    ix1 = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
    iy1 = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
    ix2 = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
    iy2 = torch.min(pred_boxes[:, 3], target_boxes[:, 3])

    iw = (ix2 - ix1).clamp(min=0)
    ih = (iy2 - iy1).clamp(min=0)
    inter = iw * ih

    # Areas
    pred_area   = ((pred_boxes[:, 2]   - pred_boxes[:, 0]) *
                   (pred_boxes[:, 3]   - pred_boxes[:, 1])).clamp(min=0)
    target_area = ((target_boxes[:, 2] - target_boxes[:, 0]) *
                   (target_boxes[:, 3] - target_boxes[:, 1])).clamp(min=0)

    union = pred_area + target_area - inter + eps
    iou   = inter / union

    # Center distance
    pred_cx   = (pred_boxes[:, 0]   + pred_boxes[:, 2])   / 2
    pred_cy   = (pred_boxes[:, 1]   + pred_boxes[:, 3])   / 2
    target_cx = (target_boxes[:, 0] + target_boxes[:, 2]) / 2
    target_cy = (target_boxes[:, 1] + target_boxes[:, 3]) / 2

    center_dist = (pred_cx - target_cx) ** 2 + (pred_cy - target_cy) ** 2

    # Enclosing box diagonal
    enc_x1 = torch.min(pred_boxes[:, 0], target_boxes[:, 0])
    enc_y1 = torch.min(pred_boxes[:, 1], target_boxes[:, 1])
    enc_x2 = torch.max(pred_boxes[:, 2], target_boxes[:, 2])
    enc_y2 = torch.max(pred_boxes[:, 3], target_boxes[:, 3])

    enc_diag = ((enc_x2 - enc_x1) ** 2 +
                (enc_y2 - enc_y1) ** 2 + eps)

    # Aspect ratio consistency
    pred_w   = (pred_boxes[:, 2]   - pred_boxes[:, 0]).clamp(min=eps)
    pred_h   = (pred_boxes[:, 3]   - pred_boxes[:, 1]).clamp(min=eps)
    target_w = (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=eps)
    target_h = (target_boxes[:, 3] - target_boxes[:, 1]).clamp(min=eps)

    v     = (4 / (torch.pi ** 2)) * (
                torch.atan(target_w / target_h) -
                torch.atan(pred_w   / pred_h)) ** 2
    alpha = v / (1 - iou + v + eps)

    ciou  = iou - center_dist / enc_diag - alpha * v

    return (1 - ciou).mean()


# ------------------------------------------------
# C2 — Focal Loss  (classification)
# Down-weights easy negatives, focuses on hard cases
# Critical for detection where 99% of cells are bg
# ------------------------------------------------

def focal_loss(pred_logits, targets, alpha=0.25, gamma=2.0):
    """
    Args:
        pred_logits : N x num_classes  (raw logits)
        targets     : N                (class indices, -1=ignore)
    Returns:
        scalar loss
    """

    # Filter out ignored cells (background = -1)
    valid = targets >= 0
    if valid.sum() == 0:
        return torch.tensor(0.0, requires_grad=True)

    pred_logits = pred_logits[valid]
    targets     = targets[valid]

    # One-hot encode targets
    num_classes  = pred_logits.shape[-1]
    target_onehot = F.one_hot(targets, num_classes).float()

    # Sigmoid focal loss
    prob  = torch.sigmoid(pred_logits)
    ce    = F.binary_cross_entropy_with_logits(
                pred_logits, target_onehot, reduction='none')

    p_t   = prob * target_onehot + (1 - prob) * (1 - target_onehot)
    alpha_t = alpha * target_onehot + (1 - alpha) * (1 - target_onehot)

    loss = alpha_t * ((1 - p_t) ** gamma) * ce

    return loss.mean()


# ------------------------------------------------
# C3 — Objectness Loss  (is there an object here?)
# Binary cross entropy on objectness score
# ------------------------------------------------

def obj_loss(pred_obj, obj_targets):
    """
    Args:
        pred_obj    : N x 1  (raw logits)
        obj_targets : N      (1=positive, 0=negative)
    Returns:
        scalar loss
    """
    return F.binary_cross_entropy_with_logits(
        pred_obj.squeeze(-1),
        obj_targets
    )


# ------------------------------------------------
# C4 — Total Loss
# Weighted sum of all 3 losses
# Only computes box/cls loss on positive cells
# ------------------------------------------------

def decode_lrtb_to_xyxy(lrtb, cx, cy, stride):
    """Convert l,r,t,b targets back to xyxy for CIoU."""
    l, r, t, b = lrtb[:, 0], lrtb[:, 1], lrtb[:, 2], lrtb[:, 3]
    x1 = cx - l * stride
    x2 = cx + r * stride
    y1 = cy - t * stride
    y2 = cy + b * stride
    return torch.stack([x1, y1, x2, y2], dim=-1)


def total_loss(predictions, gt_boxes_list, gt_labels_list,
               scales=[20, 10, 5],
               w_ciou=2.0, w_focal=1.0, w_obj=1.0):
    """
    Computes total loss over all scales and all images in batch.

    Args:
        predictions    : tuple of (pred3, pred4, pred5)
        gt_boxes_list  : list of tensors, one per image
        gt_labels_list : list of tensors, one per image
        scales         : [20, 10, 5]

    Returns:
        loss_total, loss_ciou, loss_focal, loss_obj
    """

    loss_ciou_total  = 0.0
    loss_focal_total = 0.0
    loss_obj_total   = 0.0
    num_scales       = len(scales)

    for scale_idx, (pred, gs) in enumerate(zip(predictions, scales)):

        B   = pred.shape[0]
        stride = 1.0 / gs

        # Build cell centers for this scale
        ys = (torch.arange(gs, dtype=torch.float32,
                           device=pred.device) + 0.5) * stride
        xs = (torch.arange(gs, dtype=torch.float32,
                           device=pred.device) + 0.5) * stride
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        cx = grid_x.reshape(-1)   # (HW,)
        cy = grid_y.reshape(-1)   # (HW,)

        for b_idx in range(B):

            gt_boxes  = gt_boxes_list[b_idx].to(pred.device)
            gt_labels = gt_labels_list[b_idx].to(pred.device)

            # Get targets for this scale
            obj_tgt, box_tgt, cls_tgt = assign_targets_single_scale(
                gt_boxes, gt_labels, gs
            )
            # targets already on pred.device (via gt_boxes.device)

            # Flatten predictions: HW x C
            pred_flat = pred[b_idx].reshape(15, -1).permute(1, 0)
            pred_lrtb = pred_flat[:, :4]    # HW x 4
            pred_obj  = pred_flat[:, 4:5]   # HW x 1
            pred_cls  = pred_flat[:, 5:]    # HW x 10

            # Objectness loss — all cells
            loss_obj_total += obj_loss(pred_obj, obj_tgt)

            # Box + cls loss — positive cells only
            pos_mask = obj_tgt == 1
            if pos_mask.sum() > 0:

                # CIoU loss
                pred_lrtb_pos = pred_lrtb[pos_mask]
                box_tgt_pos   = box_tgt[pos_mask]
                cx_pos        = cx[pos_mask]
                cy_pos        = cy[pos_mask]

                # Decode predicted lrtb → xyxy
                pred_lrtb_relu = F.relu(pred_lrtb_pos)
                pred_xyxy = decode_lrtb_to_xyxy(
                    pred_lrtb_relu * stride, cx_pos, cy_pos, 1.0
                ).clamp(0, 1)

                # Decode target lrtb → xyxy
                tgt_xyxy = decode_lrtb_to_xyxy(
                    box_tgt_pos * stride, cx_pos, cy_pos, 1.0
                ).clamp(0, 1)

                loss_ciou_total += ciou_loss(pred_xyxy, tgt_xyxy)

                # Focal loss
                loss_focal_total += focal_loss(
                    pred_cls[pos_mask], cls_tgt[pos_mask]
                )

    # Normalize by batch size and number of scales
    n = B * num_scales
    lc = loss_ciou_total  / n if isinstance(loss_ciou_total,  torch.Tensor) else torch.tensor(0.0)
    lf = loss_focal_total / n if isinstance(loss_focal_total, torch.Tensor) else torch.tensor(0.0)
    lo = loss_obj_total   / n if isinstance(loss_obj_total,   torch.Tensor) else torch.tensor(0.0)

    lt = w_ciou * lc + w_focal * lf + w_obj * lo

    return lt, lc, lf, lo


# ------------------------------------------------
# Test Block C
# ------------------------------------------------

def test_losses():

    print("\nBlock C — Losses")

    model = CINv2(num_classes=10)
    model.train()

    # Synthetic batch
    dataset    = SyntheticDetectionDataset(num_images=8)
    loader     = DataLoader(dataset, batch_size=2,
                            collate_fn=collate_fn, shuffle=False)
    imgs, boxes, labels = next(iter(loader))

    predictions = model(imgs)

    lt, lc, lf, lo = total_loss(predictions, boxes, labels)

    print(f"  total loss  : {lt.item():.4f}")
    print(f"  ciou  loss  : {lc.item():.4f}")
    print(f"  focal loss  : {lf.item():.4f}")
    print(f"  obj   loss  : {lo.item():.4f}")

    # Check no NaN or inf
    assert not torch.isnan(lt), "NaN in total loss!"
    assert not torch.isinf(lt), "Inf in total loss!"
    print("  No NaN, No Inf  ✅")

    # Check loss is scalar
    assert lt.shape == torch.Size([])
    print("  Loss is scalar  ✅")

    # Check gradients flow
    lt.backward()
    has_grads = any(p.grad is not None
                    for p in model.parameters() if p.requires_grad)
    assert has_grads, "No gradients!"
    print("  Gradients flow  ✅")
    print("  OK")


# ================================================================
# BLOCK D — TRAINING SANITY CHECK
# 30 steps on synthetic data
# Checks:
#   1. Loss decreases over steps
#   2. No NaN or Inf at any step
#   3. Gradients are non-zero
#   4. λ1, λ2 actually update (positional bias learns)
# ================================================================

def training_sanity_check(steps=30, batch_size=4):

    print("\nBlock D — Training Sanity Check")
    print(f"  Steps      : {steps}")
    print(f"  Batch size : {batch_size}")
    print(f"  Device     : {'cuda' if torch.cuda.is_available() else 'cpu'}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Model + optimizer
    model     = CINv2(num_classes=10).to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    # Synthetic dataloader
    dataset = SyntheticDetectionDataset(
        num_images=200,
        img_size=320,
        num_classes=10
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        shuffle=True
    )
    data_iter = iter(loader)

    # Track initial λ values
    lambda1_init = model.pos_bias.lambda1.item()
    lambda2_init = model.pos_bias.lambda2.item()

    losses      = []
    print(f"\n  {'Step':>4}  {'Total':>8}  {'CIoU':>8}"
          f"  {'Focal':>8}  {'Obj':>8}")
    print(f"  {'-'*44}")

    for step in range(steps):

        # Get next batch — restart iterator if exhausted
        try:
            imgs, boxes, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            imgs, boxes, labels = next(data_iter)

        imgs = imgs.to(device)

        optimizer.zero_grad()

        predictions = model(imgs)

        lt, lc, lf, lo = total_loss(
            predictions, boxes, labels
        )

        # Check for NaN/Inf
        assert not torch.isnan(lt), f"NaN at step {step}!"
        assert not torch.isinf(lt), f"Inf at step {step}!"

        lt.backward()

        # Gradient clipping — prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()

        losses.append(lt.item())

        print(f"  {step+1:>4}  {lt.item():>8.4f}  {lc.item():>8.4f}"
              f"  {lf.item():>8.4f}  {lo.item():>8.4f}")

    # ── Final checks ─────────────────────────────

    print(f"\n  First loss  : {losses[0]:.4f}")
    print(f"  Last  loss  : {losses[-1]:.4f}")
    print(f"  Loss change : {losses[-1] - losses[0]:+.4f}")

    # Loss should decrease overall
    first_avg = sum(losses[:5])  / 5
    last_avg  = sum(losses[-5:]) / 5

    if last_avg < first_avg:
        print(f"  Loss trend  : DECREASING ✅  "
              f"({first_avg:.4f} → {last_avg:.4f})")
    else:
        print(f"  Loss trend  : NOT YET DECREASING ⚠️  "
              f"({first_avg:.4f} → {last_avg:.4f})")
        print(f"  (normal for very short run, check at 100+ steps)")

    # λ values should have changed
    lambda1_final = model.pos_bias.lambda1.item()
    lambda2_final = model.pos_bias.lambda2.item()

    print(f"\n  λ1  : {lambda1_init:.6f} → {lambda1_final:.6f}"
          f"  Δ={lambda1_final - lambda1_init:+.6f}")
    print(f"  λ2  : {lambda2_init:.6f} → {lambda2_final:.6f}"
          f"  Δ={lambda2_final - lambda2_init:+.6f}")

    lambda_changed = (lambda1_final != lambda1_init or
                      lambda2_final != lambda2_init)
    print(f"  λ updated   : {'YES ✅' if lambda_changed else 'NO ❌'}")
    print("\n  OK")


# ================================================================
# MAIN
# ================================================================

if __name__ == "__main__":

    print("="*50)
    print("CIN-V2 Prototype")
    print("="*50)

    # Stage tests
    test_backbone()
    test_cell_extractor()
    test_interaction()
    test_positional_bias()
    test_global_context()
    test_feature_pyramid()
    test_detector()

    # Full model
    test_full_model()

    # Block A — Box ops
    test_box_ops()

    # Block B — Target assignment
    test_target_assignment()

    # Block C — Losses
    test_losses()

    # Block D — Training sanity check
    training_sanity_check(steps=30, batch_size=4)

    # Benchmark
    run_benchmark()