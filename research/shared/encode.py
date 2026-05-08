"""Batched image encoding utilities.

Centralised so all scripts use the same fast path and don't drift.
"""
from __future__ import annotations
from pathlib import Path
from typing import Iterable, List, Tuple
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def is_image(p: Path) -> bool:
    return p.suffix.lower() in EXTS


def encode_paths(
    model,
    preprocess,
    paths: List[Path],
    device: str = "cpu",
    batch_size: int = 16,
    desc: str = "encode",
    normalize: bool = True,
) -> Tuple[np.ndarray, List[int]]:
    """Encode a list of image paths in batches.

    Returns:
        feats     : (N_ok, D) float32 array of L2-normalised features
        valid_idx : indices into `paths` that were successfully encoded
                    (skipped images — corrupt / unreadable — are absent)
    """
    feats: List[np.ndarray] = []
    valid_idx: List[int] = []
    device_t = torch.device(device)

    for batch_start in tqdm(range(0, len(paths), batch_size), desc=desc, leave=False):
        batch = paths[batch_start: batch_start + batch_size]
        tensors, idx_in_batch = [], []
        for j, p in enumerate(batch):
            try:
                tensors.append(preprocess(Image.open(p).convert("RGB")))
                idx_in_batch.append(j)
            except Exception as e:
                tqdm.write(f"  ! skipped {p}: {e}")
        if not tensors:
            continue

        x = torch.stack(tensors).to(device_t)
        with torch.no_grad():
            f = model.encode_image(x).float()
            if normalize:
                f = f / f.norm(dim=-1, keepdim=True)
        f_np = f.cpu().numpy().astype(np.float32)

        feats.append(f_np)
        for j in idx_in_batch:
            valid_idx.append(batch_start + j)

    if not feats:
        return np.zeros((0, 0), dtype=np.float32), []
    return np.concatenate(feats, axis=0), valid_idx


def encode_one(model, preprocess, image: Image.Image, device: str = "cpu") -> np.ndarray:
    """Encode a single PIL image. Returns L2-normalised (D,) float32."""
    x = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        f = model.encode_image(x).float()
        f = f / f.norm(dim=-1, keepdim=True)
    return f.cpu().numpy().squeeze().astype(np.float32)
