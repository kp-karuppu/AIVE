"""
utils/logger.py
================
Simple training logger — writes to console and a log file.

Tracks per-epoch:
    - train loss (total, ciou, focal, obj)
    - val mAP, precision, recall, F1
    - learning rate
    - epoch time

Saves to logs/train_log.csv for easy plotting later.

Usage:
    logger = Logger(log_dir="logs/")
    logger.log_epoch(epoch, train_metrics, val_metrics, lr, elapsed)
    logger.close()
"""

import os
import sys
import csv
import time


class Logger:

    def __init__(self, log_dir="logs/", run_name=None):
        os.makedirs(log_dir, exist_ok=True)

        if run_name is None:
            run_name = time.strftime("%Y%m%d_%H%M%S")

        self.run_name  = run_name
        self.log_dir   = log_dir
        self.csv_path  = os.path.join(log_dir, f"{run_name}.csv")
        self.best_map  = 0.0
        self.start_time = time.time()

        # CSV header
        self._csv_fields = [
            'epoch', 'time_s',
            'loss_total', 'loss_ciou', 'loss_focal', 'loss_obj',
            'mAP', 'precision', 'recall', 'f1', 'lr'
        ]
        self._csv_file = open(self.csv_path, 'w', newline='')
        self._writer   = csv.DictWriter(self._csv_file,
                                        fieldnames=self._csv_fields)
        self._writer.writeheader()
        self._csv_file.flush()

        print(f"Logger: {self.csv_path}")

    def log_epoch(self, epoch, train_metrics, val_metrics, lr, elapsed=None):
        """
        Log one epoch.

        Args:
            epoch         : int
            train_metrics : dict with keys:
                              loss_total, loss_ciou, loss_focal, loss_obj
            val_metrics   : dict with keys:
                              mAP, precision, recall, f1
            lr            : float, current learning rate
            elapsed       : float, seconds for this epoch (optional)
        """
        if elapsed is None:
            elapsed = time.time() - self.start_time

        is_best = val_metrics.get('mAP', 0.0) > self.best_map
        if is_best:
            self.best_map = val_metrics.get('mAP', 0.0)

        # Console output
        marker    = " ★" if is_best else ""
        evaluated = val_metrics.get('mAP', 0) > 0 or \
                    val_metrics.get('precision', 0) > 0

        loss_str = (
            f"loss {train_metrics.get('loss_total', 0):.4f} "
            f"(c={train_metrics.get('loss_ciou',  0):.3f} "
            f"f={train_metrics.get('loss_focal', 0):.3f} "
            f"o={train_metrics.get('loss_obj',   0):.3f})"
        )

        if evaluated:
            val_str = (
                f"mAP {val_metrics.get('mAP',       0):.4f}  "
                f"P {val_metrics.get('precision',   0):.4f}  "
                f"R {val_metrics.get('recall',      0):.4f}  "
                f"F1 {val_metrics.get('f1',         0):.4f}"
            )
            print(f"Epoch {epoch:>3d} | {loss_str} | {val_str} | "
                  f"lr {lr:.2e} | {elapsed:.1f}s{marker}")
        else:
            print(f"Epoch {epoch:>3d} | {loss_str} | "
                  f"lr {lr:.2e} | {elapsed:.1f}s")

        # CSV row
        row = {
            'epoch'      : epoch,
            'time_s'     : round(elapsed, 2),
            'loss_total' : round(train_metrics.get('loss_total', 0), 6),
            'loss_ciou'  : round(train_metrics.get('loss_ciou',  0), 6),
            'loss_focal' : round(train_metrics.get('loss_focal', 0), 6),
            'loss_obj'   : round(train_metrics.get('loss_obj',   0), 6),
            'mAP'        : round(val_metrics.get('mAP',       0), 6),
            'precision'  : round(val_metrics.get('precision', 0), 6),
            'recall'     : round(val_metrics.get('recall',    0), 6),
            'f1'         : round(val_metrics.get('f1',        0), 6),
            'lr'         : lr,
        }
        self._writer.writerow(row)
        self._csv_file.flush()

        return is_best

    def log_batch(self, epoch, batch, num_batches, loss_total,
                  loss_ciou, loss_focal, loss_obj, interval=10):
        """
        Optional per-batch logging (every `interval` batches).
        """
        if batch % interval == 0:
            print(
                f"  [{epoch}][{batch}/{num_batches}] "
                f"loss={loss_total:.4f} "
                f"ciou={loss_ciou:.3f} "
                f"focal={loss_focal:.3f} "
                f"obj={loss_obj:.3f}"
            )

    def close(self):
        self._csv_file.close()
        elapsed = time.time() - self.start_time
        print(f"Training complete. Best mAP: {self.best_map:.4f} | "
              f"Total time: {elapsed/60:.1f} min")
        print(f"Log saved: {self.csv_path}")