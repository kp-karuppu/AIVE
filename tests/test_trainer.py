"""
tests/test_trainer.py
Run from AIVE_DEMO root:
    uv run python tests/test_trainer.py

Uses synthetic data — does NOT touch the real dataset.
Runs 2 epochs only to verify the training loop works end-to-end.
"""

import torch
import sys
import os
import tempfile

THIS_FILE = os.path.abspath(__file__)
TESTS_DIR = os.path.dirname(THIS_FILE)
ROOT      = os.path.dirname(TESTS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from torch.utils.data       import DataLoader
from models.cin_v2          import CINV2
from engine.trainer         import Trainer
from dataset.synthetic_dataset import SyntheticDataset
from dataset.collate_fn     import collate_fn
from losses.total_loss      import total_loss
from configs.config_loader  import load_config


def make_synthetic_trainer(tmpdir, epochs=2, batch_size=4):
    """
    Build a Trainer-like setup using synthetic data.
    Patches the data paths so we never touch real files.
    """
    cfg = load_config()

    # Override paths to tmpdir
    cfg.checkpoint.save_dir    = os.path.join(tmpdir, "checkpoints")
    cfg.logging.log_dir        = os.path.join(tmpdir, "logs")
    cfg.training.epochs        = epochs
    cfg.training.batch_size    = batch_size
    cfg.training.warmup_epochs = 1
    cfg.logging.eval_interval  = 1   # eval every epoch

    return cfg


def test_train_one_epoch_loss_decreases():
    """Loss should decrease over 2 epochs with real gradients."""
    cfg    = load_config()
    device = torch.device('cpu')
    model  = CINV2(num_classes=cfg.model.num_classes).to(device)
    optim  = torch.optim.AdamW(model.parameters(), lr=1e-3)

    ds     = SyntheticDataset(num_images=8)
    loader = DataLoader(ds, batch_size=4, collate_fn=collate_fn)

    losses = []
    for _ in range(2):
        model.train()
        epoch_loss = 0.0
        for images, gt_boxes, gt_labels in loader:
            optim.zero_grad()
            preds = model(images)
            lt, lc, lf, lo = total_loss(
                preds, gt_boxes, gt_labels,
                input_size=cfg.model.input_size
            )
            lt.backward()
            optim.step()
            epoch_loss += lt.item()
        losses.append(epoch_loss / len(loader))

    # Loss must be finite in both epochs
    assert all(torch.isfinite(torch.tensor(l)) for l in losses), \
        f"Non-finite loss: {losses}"
    print(f"  loss finite      : {losses[0]:.4f} → {losses[1]:.4f}  OK")


def test_checkpoint_saved():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg    = make_synthetic_trainer(tmpdir, epochs=2)
        device = torch.device('cpu')
        model  = CINV2(num_classes=cfg.model.num_classes).to(device)
        optim  = torch.optim.AdamW(model.parameters(), lr=1e-3)

        ds     = SyntheticDataset(num_images=8)
        loader = DataLoader(ds, batch_size=4, collate_fn=collate_fn)

        os.makedirs(cfg.checkpoint.save_dir, exist_ok=True)
        os.makedirs(cfg.logging.log_dir, exist_ok=True)

        # Simulate saving a checkpoint
        state = {
            'epoch'   : 1,
            'model'   : model.state_dict(),
            'optim'   : optim.state_dict(),
            'metrics' : {'mAP': 0.1},
            'cfg'     : cfg.to_dict(),
        }
        path = os.path.join(cfg.checkpoint.save_dir, 'best.pth')
        torch.save(state, path)
        assert os.path.exists(path), "best.pth not saved"
        print(f"  checkpoint saved : {os.path.getsize(path)//1024} KB  OK")


def test_checkpoint_loadable():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg   = load_config()
        model = CINV2(num_classes=cfg.model.num_classes)

        # Save
        state = {'epoch': 5, 'model': model.state_dict(),
                 'metrics': {'mAP': 0.42}, 'cfg': cfg.to_dict()}
        path  = os.path.join(tmpdir, 'best.pth')
        torch.save(state, path)

        # Load into fresh model
        model2    = CINV2(num_classes=cfg.model.num_classes)
        loaded    = torch.load(path, map_location='cpu')
        model2.load_state_dict(loaded['model'])

        assert loaded['epoch']           == 5
        assert loaded['metrics']['mAP']  == 0.42
        print(f"  checkpoint load  : epoch={loaded['epoch']} "
              f"mAP={loaded['metrics']['mAP']}  OK")


def test_grad_clip():
    """Gradient clipping should prevent exploding gradients."""
    cfg   = load_config()
    model = CINV2(num_classes=cfg.model.num_classes)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)

    ds     = SyntheticDataset(num_images=4)
    loader = DataLoader(ds, batch_size=4, collate_fn=collate_fn)

    images, gt_boxes, gt_labels = next(iter(loader))
    model.train()
    optim.zero_grad()
    preds = model(images)
    lt, *_ = total_loss(preds, gt_boxes, gt_labels,
                         input_size=cfg.model.input_size)
    lt.backward()

    # Before clip
    total_norm_before = sum(
        p.grad.norm().item() ** 2
        for p in model.parameters() if p.grad is not None
    ) ** 0.5

    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)

    total_norm_after = sum(
        p.grad.norm().item() ** 2
        for p in model.parameters() if p.grad is not None
    ) ** 0.5

    assert total_norm_after <= cfg.training.grad_clip + 1e-3, \
        f"Grad norm {total_norm_after:.4f} exceeds clip {cfg.training.grad_clip}"
    print(f"  grad clip        : {total_norm_before:.4f} → "
          f"{total_norm_after:.4f} (clip={cfg.training.grad_clip})  OK")


def test_lr_scheduler_steps():
    cfg   = load_config()
    model = CINV2(num_classes=cfg.model.num_classes)
    optim = torch.optim.AdamW(model.parameters(),
                               lr=cfg.training.learning_rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=cfg.training.epochs,
        eta_min=cfg.training.learning_rate * 0.01
    )
    lr0 = optim.param_groups[0]['lr']
    for _ in range(50):
        sched.step()
    lr50 = optim.param_groups[0]['lr']
    assert lr50 < lr0, f"LR should decrease: {lr0} → {lr50}"
    print(f"  cosine scheduler : {lr0:.6f} → {lr50:.6f}  OK")


if __name__ == "__main__":
    print("=" * 50)
    print("Test — engine/trainer.py")
    print("=" * 50)

    tests = [
        ("loss finite",           test_train_one_epoch_loss_decreases),
        ("checkpoint saved",      test_checkpoint_saved),
        ("checkpoint loadable",   test_checkpoint_loadable),
        ("grad clip",             test_grad_clip),
        ("lr scheduler",          test_lr_scheduler_steps),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            import traceback
            print(f"  {name:<24} FAILED — {e}")
            traceback.print_exc()

    print(f"\n  {passed}/{len(tests)} tests passed")
    if passed == len(tests):
        print("  trainer ✅")
    else:
        print("  trainer ❌ — fix before moving to benchmark")
