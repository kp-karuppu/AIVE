"""
engine/trainer.py
==================
Full training loop for CIN-V2.

Flow per epoch:
  1. Train loop  — forward, loss, backward, optimizer step
  2. LR scheduler step
  3. Eval loop   — every eval_interval epochs
  4. Save checkpoint if best mAP
  5. Log metrics

Usage:
    from engine.trainer import Trainer
    trainer = Trainer(cfg)
    trainer.run()
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.cin_v2          import CINV2
from losses.total_loss      import total_loss
from engine.evaluator       import Evaluator
from dataset.coco_dataset   import CocoDataset
from dataset.transforms     import TrainTransform, ValTransform
from dataset.collate_fn     import collate_fn
from utils.logger           import Logger
from configs.config_loader  import load_config


class Trainer:

    def __init__(self, cfg=None, cfg_path=None):
        """
        Args:
            cfg      : Config object (if already loaded)
            cfg_path : str, path to config.yaml (if not loaded)
        """
        if cfg is None:
            cfg = load_config(cfg_path)
        self.cfg = cfg

        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        print(f"Device: {self.device}")

        self._build_model()
        self._build_datasets()
        self._build_optimizer()
        self._build_scheduler()

        self.logger = Logger(
            log_dir=self.cfg.logging.log_dir,
            run_name=time.strftime("%Y%m%d_%H%M%S")
        )

        os.makedirs(self.cfg.checkpoint.save_dir, exist_ok=True)

    def _build_model(self):
        self.model = CINV2(
            num_classes=self.cfg.model.num_classes,
            channels=self.cfg.model.channels
        ).to(self.device)

        total = sum(p.numel() for p in self.model.parameters())
        print(f"Model params: {total:,}")

    def _build_datasets(self):
        coco_id_to_idx = self.cfg.coco_id_to_idx

        train_ds = CocoDataset(
            img_dir        = self.cfg.data.train_dir,
            ann_file       = self.cfg.data.train_ann,
            transform      = TrainTransform(self.cfg.model.input_size),
            coco_id_to_idx = coco_id_to_idx
        )
        val_ds = CocoDataset(
            img_dir        = self.cfg.data.valid_dir,
            ann_file       = self.cfg.data.valid_ann,
            transform      = ValTransform(self.cfg.model.input_size),
            coco_id_to_idx = coco_id_to_idx
        )

        self.train_loader = DataLoader(
            train_ds,
            batch_size  = self.cfg.training.batch_size,
            shuffle     = True,
            num_workers = self.cfg.data.num_workers,
            collate_fn  = collate_fn,
            pin_memory  = self.cfg.data.pin_memory
        )
        self.val_loader = DataLoader(
            val_ds,
            batch_size  = self.cfg.training.batch_size,
            shuffle     = False,
            num_workers = self.cfg.data.num_workers,
            collate_fn  = collate_fn,
            pin_memory  = self.cfg.data.pin_memory
        )

        print(f"Train: {len(train_ds)} images  "
              f"Val: {len(val_ds)} images")

    def _build_optimizer(self):
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr           = self.cfg.training.learning_rate,
            weight_decay = self.cfg.training.weight_decay
        )

    def _build_scheduler(self):
        sched = self.cfg.training.lr_scheduler
        if sched == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max  = self.cfg.training.epochs,
                eta_min = self.cfg.training.learning_rate * 0.01
            )
        elif sched == 'step':
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=30, gamma=0.1
            )
        else:
            self.scheduler = None

    def train_one_epoch(self, epoch):
        self.model.train()
        total_lt = total_lc = total_lf = total_lo = 0.0
        num_batches = len(self.train_loader)

        for batch_idx, (images, gt_boxes_list, gt_labels_list) \
                in enumerate(self.train_loader):

            images         = images.to(self.device)
            gt_boxes_list  = [b.to(self.device) for b in gt_boxes_list]
            gt_labels_list = [l.to(self.device) for l in gt_labels_list]

            # Warmup LR
            if epoch <= self.cfg.training.warmup_epochs:
                warmup_factor = (epoch - 1 + batch_idx / num_batches) \
                                / self.cfg.training.warmup_epochs
                for pg in self.optimizer.param_groups:
                    pg['lr'] = self.cfg.training.learning_rate * warmup_factor

            self.optimizer.zero_grad()

            predictions = self.model(images)

            lt, lc, lf, lo = total_loss(
                predictions,
                gt_boxes_list,
                gt_labels_list,
                w_ciou      = self.cfg.loss.w_ciou,
                w_focal     = self.cfg.loss.w_focal,
                w_obj       = self.cfg.loss.w_obj,
                focal_alpha = self.cfg.loss.focal_alpha,
                focal_gamma = self.cfg.loss.focal_gamma,
                input_size  = self.cfg.model.input_size
            )

            lt.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.cfg.training.grad_clip
            )

            self.optimizer.step()

            total_lt += lt.item()
            total_lc += lc.item()
            total_lf += lf.item()
            total_lo += lo.item()

            self.logger.log_batch(
                epoch, batch_idx, num_batches,
                lt.item(), lc.item(), lf.item(), lo.item(),
                interval=self.cfg.logging.log_interval
            )

        n = num_batches
        return {
            'loss_total' : total_lt / n,
            'loss_ciou'  : total_lc / n,
            'loss_focal' : total_lf / n,
            'loss_obj'   : total_lo / n,
        }

    def save_checkpoint(self, epoch, metrics, is_best):
        state = {
            'epoch'   : epoch,
            'model'   : self.model.state_dict(),
            'optim'   : self.optimizer.state_dict(),
            'metrics' : metrics,
            'cfg'     : self.cfg.to_dict(),
        }
        save_dir = self.cfg.checkpoint.save_dir

        if self.cfg.checkpoint.save_last:
            torch.save(state, os.path.join(save_dir, 'last.pth'))

        if is_best and self.cfg.checkpoint.save_best:
            torch.save(state, os.path.join(save_dir, 'best.pth'))
            print(f"  → Saved best.pth  (mAP={metrics.get('mAP',0):.4f})")

    def run(self):
        """Full training loop."""
        cfg        = self.cfg
        evaluator  = Evaluator(self.model, self.val_loader, cfg)
        best_map   = 0.0

        print(f"\nStarting training — {cfg.training.epochs} epochs")
        print("=" * 55)

        for epoch in range(1, cfg.training.epochs + 1):
            t0 = time.time()

            # Train
            train_metrics = self.train_one_epoch(epoch)

            # LR scheduler step (skip warmup epochs)
            if self.scheduler and epoch > cfg.training.warmup_epochs:
                self.scheduler.step()

            # Current LR
            lr = self.optimizer.param_groups[0]['lr']

            # Evaluate
            if epoch % cfg.logging.eval_interval == 0 \
                    or epoch == cfg.training.epochs:
                val_metrics = evaluator.run(verbose=False)
            else:
                val_metrics = {'mAP': 0.0, 'precision': 0.0,
                               'recall': 0.0, 'f1': 0.0}

            elapsed = time.time() - t0
            is_best = self.logger.log_epoch(
                epoch, train_metrics, val_metrics, lr, elapsed
            )

            self.save_checkpoint(epoch, val_metrics, is_best)

        self.logger.close()
        print(f"\nBest mAP: {self.logger.best_map:.4f}")
        print(f"Checkpoints: {cfg.checkpoint.save_dir}")
