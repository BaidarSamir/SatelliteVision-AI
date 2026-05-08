"""Standard N-way K-shot episodic evaluation on precomputed features.

Implements paper Algorithm 1 (Qiu et al. 2024, p. 371):

    for episode in 1..E:
        sample N classes from the test pool
        sample K support + M query images per class
        prototypes = mean of L2-normalised support features  (re-normalised)
        classify each query by argmax of cosine similarity to prototypes
        record episode accuracy
    return mean ± std over E episodes

Why this matters:
    Your existing notebooks ran ONE episode at WAY=21/30/45 (all classes).
    The literature standard is N=5, K∈{1,5}, averaged over ~300 random episodes.
    Without this, your numbers are not directly comparable to paper Table 3.

Run example (PowerShell):
    python episodic_eval.py `
        --features-root "D:\features\clip_exp\features\ViT-B-16" `
        --dataset ucm --way 5 --shot 1 --episodes 300
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.feature_io import load_features, all_classes, merged_class_features  # noqa: E402


def normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalise along the last axis."""
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def run_episode(class_pool, features_by_class, way, shot, query, rng):
    """Single N-way K-shot episode. Returns accuracy or None if not enough data."""
    classes = rng.choice(class_pool, size=way, replace=False)
    protos, q_feats, q_labels = [], [], []
    for ci, cls in enumerate(classes):
        feats = features_by_class[cls]
        if len(feats) < shot + query:
            return None
        idx = rng.permutation(len(feats))
        sup = normalize(feats[idx[:shot]])
        proto = sup.mean(axis=0)
        proto = proto / (np.linalg.norm(proto) + 1e-12)
        protos.append(proto)
        q_feats.append(normalize(feats[idx[shot:shot + query]]))
        q_labels.extend([ci] * query)

    P = np.stack(protos)                      # (way, D)
    Q = np.concatenate(q_feats, axis=0)       # (way * query, D)
    sims = Q @ P.T                            # cosine similarity
    preds = sims.argmax(axis=-1)
    return float((preds == np.array(q_labels)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-root", required=True, type=Path,
                    help="Path that directly contains <dataset>/<split>/<class>/*.npy")
    ap.add_argument("--dataset", required=True,
                    help="Dataset folder name (ucm, aid, nwpu-resisc45, ...)")
    ap.add_argument("--way", type=int, default=5)
    ap.add_argument("--shot", type=int, default=1)
    ap.add_argument("--query", type=int, default=15)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-test-only", action="store_true",
                    help="Sample only from the 'test' split (paper class-wise FSL setting). "
                         "Default: pool all splits (paper §4.1.2 'whole-dataset' setting).")
    args = ap.parse_args()

    feats = load_features(args.features_root, args.dataset)
    if not feats:
        raise SystemExit(f"No features found under {args.features_root / args.dataset}")

    if args.use_test_only and "test" in feats:
        class_pool = sorted(feats["test"].keys())
        features_by_class = {c: feats["test"][c] for c in class_pool}
    else:
        class_pool = all_classes(feats)
        features_by_class = {c: merged_class_features(feats, c) for c in class_pool}

    n_imgs = sum(len(v) for v in features_by_class.values())
    print(f"Dataset: {args.dataset}  |  classes: {len(class_pool)}  |  total images: {n_imgs}")

    # Sanity-check we have enough data per class for the requested setting.
    too_few = [c for c, v in features_by_class.items()
               if len(v) < args.shot + args.query]
    if too_few:
        print(f"WARNING: {len(too_few)} classes have fewer than "
              f"{args.shot + args.query} images and will be skipped: "
              f"{too_few[:5]}{'…' if len(too_few) > 5 else ''}")

    rng = np.random.default_rng(args.seed)
    accs, skipped = [], 0
    for _ in tqdm(range(args.episodes), desc=f"{args.way}-way {args.shot}-shot"):
        a = run_episode(class_pool, features_by_class, args.way, args.shot, args.query, rng)
        if a is None:
            skipped += 1
        else:
            accs.append(a)
    accs = np.asarray(accs)

    if not len(accs):
        raise SystemExit(
            f"All {args.episodes} episodes were skipped (not enough images per class). "
            f"Try a smaller --way or --query.")

    print(f"\n{args.way}-way {args.shot}-shot   "
          f"episodes_ok={len(accs)} (skipped={skipped})   "
          f"acc = {accs.mean()*100:.2f} ± {accs.std()*100:.2f}")


if __name__ == "__main__":
    main()
