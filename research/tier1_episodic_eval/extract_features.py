"""Extract image features with CLIP / Remote-CLIP / OpenCLIP backbones and
save them in the survey-authors' on-disk format:

    <out_root>/<dataset_name>/<split>/<class>/<image>.npy

Use this only if you don't already have features from Kaggle. CPU is fine
for ViT-B/16 on UCM (~5 min with batching). NWPU is 31 500 images — much
better to run this on Kaggle GPU and download the .npy folder.

Run example:
    python extract_features.py `
        --data-root "D:\datasets\ucm" --out-root "D:\features\ViT-B-16" `
        --dataset-name ucm --model ViT-B-16 --pretrained laion2b_s34b_b88k

Remote-CLIP example (download .pt from HuggingFace `chendelong/RemoteCLIP`):
    python extract_features.py ... --model ViT-L-14 --pretrained openai `
        --remoteclip-ckpt "D:\models\RemoteCLIP-ViT-L-14.pt"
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
                    help="Folder with <split>/<class>/<image> structure.")
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--dataset-name", required=True)
    ap.add_argument("--model", default="ViT-B-16")
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k")
    ap.add_argument("--remoteclip-ckpt", default=None,
                    help="Optional Remote-CLIP .pt — overrides pretrained weights.")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    if not args.data_root.exists():
        raise SystemExit(f"data-root not found: {args.data_root}")

    splits = sorted(d.name for d in args.data_root.iterdir() if d.is_dir())
    if not splits:
        raise SystemExit(
            f"No split folders found under {args.data_root}. Expected "
            f"<data-root>/<split>/<class>/<image>.")
    print(f"Splits: {splits}")

    model, preprocess, _ = load_clip(
        model_name=args.model, pretrained=args.pretrained,
        remoteclip_ckpt=args.remoteclip_ckpt, device=args.device,
    )

    out_base = args.out_root / args.dataset_name
    for split in splits:
        class_dirs = sorted(d for d in (args.data_root / split).iterdir() if d.is_dir())
        for cls_dir in tqdm(class_dirs, desc=f"{split}", unit="class"):
            out_dir = out_base / split / cls_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)

            # Skip already-encoded images (resume on interrupt).
            todo = []
            for img_path in sorted(cls_dir.iterdir()):
                if not is_image(img_path):
                    continue
                if (out_dir / (img_path.stem + ".npy")).exists():
                    continue
                todo.append(img_path)
            if not todo:
                continue

            feats, valid_idx = encode_paths(
                model, preprocess, todo,
                device=args.device, batch_size=args.batch_size,
                desc=f"{split}/{cls_dir.name}",
            )
            for k, j in enumerate(valid_idx):
                img_path = todo[j]
                np.save(out_dir / (img_path.stem + ".npy"), feats[k])

    print(f"\nDone. Features at {out_base}")


if __name__ == "__main__":
    main()
