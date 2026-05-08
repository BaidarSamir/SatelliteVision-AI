"""Pre-compute class prototypes from real images for the live CLIP backend.

For each class:
    - Pick K random support images.
    - Encode them with CLIP image encoder (batched).
    - L2-normalise each feature, take the mean, re-normalise.
    - Save as <out_dir>/<class>.npy

Run example:
    python build_prototypes.py `
        --data-root "D:\datasets\aid" `
        --out-dir "C:\Users\xps\Desktop\GitHub\Projet2CS\prototypes" `
        --shots 5
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.clip_loader import load_clip  # noqa: E402
from shared.encode import encode_paths, is_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path,
                    help="Folder with <class>/<image> subfolders (use train OR test split).")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--shots", type=int, default=5,
                    help="K = number of support images per class.")
    ap.add_argument("--model", default="ViT-B-16")
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k")
    ap.add_argument("--remoteclip-ckpt", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.data_root.exists():
        raise SystemExit(f"data-root not found: {args.data_root}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    model, preprocess, _ = load_clip(
        model_name=args.model, pretrained=args.pretrained,
        remoteclip_ckpt=args.remoteclip_ckpt, device=args.device,
    )

    classes = sorted(d.name for d in args.data_root.iterdir() if d.is_dir())
    if not classes:
        raise SystemExit(f"No class subfolders found under {args.data_root}.")
    print(f"Building prototypes for {len(classes)} classes (K={args.shots} shots)")

    for cls in tqdm(classes, desc="classes"):
        imgs = [p for p in sorted((args.data_root / cls).iterdir()) if is_image(p)]
        if not imgs:
            tqdm.write(f"  ! {cls}: no images, skipped")
            continue
        if len(imgs) <= args.shots:
            picks = imgs
        else:
            picks = [imgs[i] for i in rng.choice(len(imgs), args.shots, replace=False)]

        feats, _ = encode_paths(
            model, preprocess, picks,
            device=args.device, batch_size=args.batch_size,
            desc=cls,
        )
        if len(feats) == 0:
            tqdm.write(f"  ! {cls}: all support images failed to encode, skipped")
            continue

        proto = feats.mean(axis=0)
        proto = proto / (np.linalg.norm(proto) + 1e-12)
        np.save(args.out_dir / f"{cls}.npy", proto.astype(np.float32))

    with open(args.out_dir / "classes.txt", "w", encoding="utf-8") as f:
        for c in sorted(p.stem for p in args.out_dir.glob("*.npy")):
            f.write(c + "\n")
    print(f"\nDone. Prototypes saved to {args.out_dir}")


if __name__ == "__main__":
    main()
