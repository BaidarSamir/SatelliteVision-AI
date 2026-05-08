"""Zero-shot CLIP classification on a remote-sensing dataset.

This is paper Approach C (§3.3.1, "Prompt engineering"). No support set,
no training: we use class names as prompts and compare image embeddings
to text embeddings.

For each image:
    1. Encode with CLIP image encoder.
    2. For each class, average text embeddings across multiple prompt
       templates ("a satellite photo of a {}", ...).
    3. Predict argmax cosine similarity.

Run example:
    python zeroshot_clip.py --data-root "D:\datasets\ucm\test" `
        --model ViT-B-16 --pretrained laion2b_s34b_b88k

If you also want Remote-CLIP, pass --remoteclip-ckpt path/to/RemoteCLIP.pt
"""
from __future__ import annotations
import argparse
import sys
import csv
from pathlib import Path
from typing import List, Tuple
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.clip_loader import load_clip  # noqa: E402
from shared.encode import encode_paths, is_image  # noqa: E402

TEMPLATES = [
    "a satellite photo of a {}.",
    "an aerial photo of a {}.",
    "a satellite image of {}.",
    "aerial imagery of {}.",
    "a remote sensing image of a {}.",
]


def humanize(class_name: str) -> str:
    return class_name.replace("_", " ").replace("-", " ").lower().strip()


def encode_text_prototypes(model, tokenizer, classes, device):
    """One averaged, L2-normalised text embedding per class. Shape (C, D)."""
    protos = []
    with torch.no_grad():
        for cls in classes:
            prompts = [t.format(humanize(cls)) for t in TEMPLATES]
            tok = tokenizer(prompts).to(device)
            feats = model.encode_text(tok).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            proto = feats.mean(dim=0)
            proto = proto / proto.norm()
            protos.append(proto.cpu().numpy().astype(np.float32))
    return np.stack(protos)


def collect_paths(data_root: Path, classes: List[str]) -> List[Tuple[int, Path]]:
    items: List[Tuple[int, Path]] = []
    for ci, cls in enumerate(classes):
        for p in sorted((data_root / cls).iterdir()):
            if is_image(p):
                items.append((ci, p))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path,
                    help="Folder with <class>/<image> structure (typically the 'test' split).")
    ap.add_argument("--model", default="ViT-B-16")
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k")
    ap.add_argument("--remoteclip-ckpt", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--report-csv", type=Path, default=None,
                    help="Optional CSV path to dump per-image predictions.")
    args = ap.parse_args()

    if not args.data_root.exists():
        raise SystemExit(f"data-root not found: {args.data_root}")

    classes = sorted(d.name for d in args.data_root.iterdir() if d.is_dir())
    if not classes:
        raise SystemExit(f"No class subfolders under {args.data_root}.")
    print(f"Found {len(classes)} classes")

    model, preprocess, tokenizer = load_clip(
        model_name=args.model, pretrained=args.pretrained,
        remoteclip_ckpt=args.remoteclip_ckpt, device=args.device,
    )

    text_protos = encode_text_prototypes(model, tokenizer, classes, args.device)  # (C, D)

    items = collect_paths(args.data_root, classes)
    if not items:
        raise SystemExit(f"No images found under {args.data_root}.")
    print(f"Encoding {len(items)} images in batches of {args.batch_size}…")

    paths = [p for _, p in items]
    feats, valid_idx = encode_paths(
        model, preprocess, paths,
        device=args.device, batch_size=args.batch_size, desc="zeroshot",
    )

    # Map each encoded feature back to its (true_class_idx, path).
    valid_items = [items[j] for j in valid_idx]

    sims = feats @ text_protos.T          # (N, C)
    preds = sims.argmax(axis=-1)
    truths = np.asarray([ci for ci, _ in valid_items])

    correct = int((preds == truths).sum())
    total = len(truths)

    # Per-class accuracy
    per_class = {c: [0, 0] for c in classes}
    rows = []
    for k in range(total):
        ci, p = valid_items[k]
        ok = int(preds[k] == ci)
        per_class[classes[ci]][0] += ok
        per_class[classes[ci]][1] += 1
        rows.append({
            "filename": p.name,
            "true_class": classes[ci],
            "predicted_class": classes[int(preds[k])],
            "correct": bool(ok),
            "confidence": float(sims[k, preds[k]]),
        })

    print()
    for c in classes:
        h, n = per_class[c]
        print(f"  {c:30s} {h:4d}/{n:4d} = {h / max(n, 1):.2%}")

    print(f"\nOverall zero-shot accuracy: {correct / max(total, 1):.4f} "
          f"({correct}/{total})  [{args.model}, {args.pretrained}]")

    if args.report_csv:
        args.report_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote per-image predictions to {args.report_csv}")


if __name__ == "__main__":
    main()
