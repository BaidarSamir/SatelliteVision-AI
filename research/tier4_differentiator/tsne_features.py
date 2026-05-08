"""Side-by-side t-SNE of features from two backbones on the same dataset.

Use this to *visually* show that a domain-adapted backbone (Remote-CLIP)
clusters RS scene classes more tightly than a generic one (CLIP).
Single figure, big slide impact.

Run example:
    python tsne_features.py `
        --features-root-a "D:\features\clip_exp\features\ViT-B-16" `
        --features-root-b "D:\features\clip_exp\features\ViT-L-14_remoteclip" `
        --label-a "CLIP ViT-B/16" `
        --label-b "Remote-CLIP ViT-L/14" `
        --dataset aid `
        --out "tsne_aid.png"
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.feature_io import load_features, merged_class_features, all_classes  # noqa: E402


def collect(features_root: Path, dataset: str, n_per_class: int, classes_pick):
    feats = load_features(features_root, dataset)
    X, y = [], []
    rng = np.random.default_rng(0)
    for ci, c in enumerate(classes_pick):
        v = merged_class_features(feats, c)
        if len(v) == 0:
            continue
        idx = rng.choice(len(v), min(n_per_class, len(v)), replace=False)
        X.append(v[idx])
        y.extend([ci] * len(idx))
    if not X:
        raise SystemExit(f"No features collected for {dataset} at {features_root}")
    return np.concatenate(X), np.array(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-root-a", required=True, type=Path)
    ap.add_argument("--features-root-b", required=True, type=Path)
    ap.add_argument("--label-a", default="Backbone A")
    ap.add_argument("--label-b", default="Backbone B")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default="tsne.png")
    ap.add_argument("--n-classes", type=int, default=8)
    ap.add_argument("--n-per-class", type=int, default=50)
    ap.add_argument("--perplexity", type=float, default=20.0)
    args = ap.parse_args()

    # Pick a common set of classes (whichever backbone has fewer, intersect).
    feats_a = load_features(args.features_root_a, args.dataset)
    feats_b = load_features(args.features_root_b, args.dataset)
    classes_common = sorted(set(all_classes(feats_a)) & set(all_classes(feats_b)))
    if not classes_common:
        raise SystemExit("No overlapping classes between the two feature roots.")
    rng = np.random.default_rng(0)
    classes_pick = list(rng.choice(classes_common, size=min(args.n_classes, len(classes_common)),
                                   replace=False))

    Xa, ya = collect(args.features_root_a, args.dataset, args.n_per_class, classes_pick)
    Xb, yb = collect(args.features_root_b, args.dataset, args.n_per_class, classes_pick)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, X, y, label in [(axes[0], Xa, ya, args.label_a),
                            (axes[1], Xb, yb, args.label_b)]:
        emb = TSNE(n_components=2, init="pca",
                   perplexity=args.perplexity, random_state=0).fit_transform(X)
        for ci, c in enumerate(classes_pick):
            m = y == ci
            ax.scatter(emb[m, 0], emb[m, 1], s=14, alpha=0.7, label=c)
        ax.set_title(label)
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(fontsize=7, markerscale=1.0, loc="best")
    plt.suptitle(f"t-SNE of {args.dataset} features  |  {len(classes_pick)} classes "
                 f"× {args.n_per_class} images")
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
