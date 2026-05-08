"""Load image features in the format produced by the survey authors' script
`saveFeatures_subfolder_aid_nwpu_whu.py`:

    <features_root>/<dataset>/<split>/<class>/<image>.npy

Each .npy file is a 1D feature vector for one image. This module gives you
class-keyed numpy arrays of shape (N_images, D_feature) per split.
"""
from pathlib import Path
from typing import Dict, List
import numpy as np


def load_features(features_root: Path, dataset: str,
                  splits=("train", "val", "test")) -> Dict[str, Dict[str, np.ndarray]]:
    """Return {split: {class_name: array of shape (N, D)}}."""
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for split in splits:
        split_dir = features_root / dataset / split
        if not split_dir.exists():
            continue
        out[split] = {}
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            vecs = [np.load(p) for p in sorted(cls_dir.glob("*.npy"))]
            if vecs:
                out[split][cls_dir.name] = np.stack(vecs).astype(np.float32)
    return out


def all_classes(features: Dict[str, Dict[str, np.ndarray]]) -> List[str]:
    """Sorted list of class names found across any split."""
    s: set = set()
    for split_data in features.values():
        s.update(split_data.keys())
    return sorted(s)


def merged_class_features(features: Dict[str, Dict[str, np.ndarray]],
                          class_name: str) -> np.ndarray:
    """Concatenate a class's features from train/val/test into one (N, D) array.

    Use this when you want the full pool of images for a class, regardless of
    which split they originally fell in (the paper's "whole-dataset" setting).
    """
    arrs = [sd[class_name] for sd in features.values() if class_name in sd]
    if not arrs:
        return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(arrs, axis=0)
