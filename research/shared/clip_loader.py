"""Helper for loading CLIP / OpenCLIP / Remote-CLIP backbones with clear
diagnostics on partial state-dict loads.

Used by extract_features.py, build_prototypes.py, zeroshot_clip.py, backend.py
so they all behave identically and stay in sync.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional, Tuple
import torch
import open_clip


def load_clip(
    model_name: str = "ViT-B-16",
    pretrained: str = "laion2b_s34b_b88k",
    remoteclip_ckpt: Optional[str] = None,
    device: str = "cpu",
) -> Tuple[torch.nn.Module, callable, callable]:
    """Returns (model, preprocess, tokenizer).

    If `remoteclip_ckpt` is given, the Remote-CLIP weights are loaded into
    the model after creation and the number of missing/unexpected keys is
    printed so partial loads don't go unnoticed.
    """
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    tokenizer = open_clip.get_tokenizer(model_name)

    if remoteclip_ckpt:
        ckpt_path = Path(remoteclip_ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Remote-CLIP checkpoint not found: {ckpt_path}")
        sd = torch.load(ckpt_path, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        result = model.load_state_dict(sd, strict=False)
        n_total = len(model.state_dict())
        n_loaded = n_total - len(result.missing_keys)
        print(
            f"[Remote-CLIP] loaded {n_loaded}/{n_total} keys from {ckpt_path.name}  "
            f"| missing={len(result.missing_keys)}  unexpected={len(result.unexpected_keys)}"
        )
        if len(result.missing_keys) > n_total * 0.5:
            print("  WARNING: more than half the keys are missing — the checkpoint "
                  "probably doesn't match this model architecture.")
            if result.unexpected_keys[:3]:
                print("  Sample unexpected keys:", result.unexpected_keys[:3])
            if result.missing_keys[:3]:
                print("  Sample missing keys  :", result.missing_keys[:3])

    model.to(device).eval()
    return model, preprocess, tokenizer
