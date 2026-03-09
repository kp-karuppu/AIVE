"""
configs/config_loader.py
=========================
Loads config.yaml and exposes it as a nested dot-accessible object.

Usage:
    from configs.config_loader import load_config

    cfg = load_config()                          # loads default config.yaml
    cfg = load_config("configs/config.yaml")     # explicit path

    # Dot access
    print(cfg.model.num_classes)    # 10
    print(cfg.training.batch_size)  # 8
    print(cfg.loss.w_ciou)          # 2.0

No external dependencies beyond PyYAML (already in torch ecosystem).
"""

import os
import sys
import yaml


class Config:
    """
    Wraps a dict so values are accessible as attributes.
    Nested dicts become nested Config objects.

    cfg.model.num_classes  instead of  cfg['model']['num_classes']
    """

    def __init__(self, d):
        for key, value in d.items():
            if isinstance(value, dict):
                # Keep as plain dict if keys are non-string (e.g. coco_id_to_idx)
                if not all(isinstance(k, str) for k in value.keys()):
                    setattr(self, key, value)
                    continue
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    def __repr__(self):
        items = {k: v for k, v in self.__dict__.items()}
        return f"Config({items})"

    def to_dict(self):
        """Convert back to plain dict (useful for logging)."""
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result


def load_config(path=None):
    """
    Load config.yaml and return a Config object.

    Args:
        path: path to yaml file. If None, looks for
              configs/config.yaml relative to project root.

    Returns:
        Config object with dot-accessible attributes.
    """
    if path is None:
        # Find project root — works from any subdirectory
        this_dir = os.path.dirname(os.path.abspath(__file__))
        root     = os.path.dirname(this_dir)
        path     = os.path.join(root, "configs", "config.yaml")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Config not found: {path}")

    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    return Config(raw)


if __name__ == "__main__":
    # Quick test
    THIS_FILE = os.path.abspath(__file__)
    ROOT      = os.path.dirname(os.path.dirname(THIS_FILE))
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

    cfg = load_config()

    print("Config loaded successfully")
    print(f"  num_classes  : {cfg.model.num_classes}")
    print(f"  input_size   : {cfg.model.input_size}")
    print(f"  batch_size   : {cfg.training.batch_size}")
    print(f"  epochs       : {cfg.training.epochs}")
    print(f"  lr           : {cfg.training.learning_rate}")
    print(f"  w_ciou       : {cfg.loss.w_ciou}")
    print(f"  iou_thresh   : {cfg.nms.iou_threshold}")
    print(f"  classes      : {cfg.classes}")
    print(f"  grid_sizes   : {cfg.model.grid_sizes}")