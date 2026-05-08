"""Cross-dataset few-shot evaluation: prototypes from dataset A,
queries from dataset B (paper §4.2 — domain shift direction).

Story: a feature space that's robust to domain shift will keep
overlapping-semantics classes together even when sensors / locations
change. Numbers go down; the gap is the story.

The OVERLAPS dict maps AID class names → NWPU class names for
classes whose semantics overlap. **Verify these against your actual
feature directory names before running** — case and underscores
matter.

Run example:
    python cross_dataset.py `
        --features-root "D:\features\clip_exp\features\ViT-B-16" `
        --src aid --tgt nwpu-resisc45 --shot 5 --episodes 200
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.feature_io import load_features, merged_class_features  # noqa: E402

# ---------- overlap mapping ------------------------------------------------
# Edit / verify these against your actual feature directory names.
OVERLAPS = {
    ("aid", "nwpu-resisc45"): {
        "Airport":           "airport",
        "BareLand":          "bare_land",
        "Beach":             "beach",
        "Bridge":            "bridge",
        "Church":            "church",
        "Commercial":        "commercial_area",
        "DenseResidential":  "dense_residential",
        "Desert":            "desert",
        "Farmland":          "rectangular_farmland",
        "Forest":             "forest",
        "Industrial":        "industrial_area",
        "Meadow":            "meadow",
        "MediumResidential": "medium_residential",
        "Mountain":          "mountain",
        "Parking":           "parking_lot",
        "Port":              "harbor",
        "RailwayStation":    "railway_station",
        "River":             "river",
        "SparseResidential": "sparse_residential",
        "Stadium":           "stadium",
        "StorageTanks":      "storage_tank",
        "Viaduct":           "overpass",
    },
    # Add the reverse mapping for symmetry if you want.
    ("nwpu-resisc45", "aid"): None,  # populated automatically below
}
if OVERLAPS[("nwpu-resisc45", "aid")] is None:
    OVERLAPS[("nwpu-resisc45", "aid")] = {v: k for k, v in OVERLAPS[("aid", "nwpu-resisc45")].items()}


def normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-root", required=True, type=Path)
    ap.add_argument("--src", required=True, help="Source dataset for prototypes")
    ap.add_argument("--tgt", required=True, help="Target dataset for queries")
    ap.add_argument("--shot", type=int, default=5)
    ap.add_argument("--query", type=int, default=15)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    mapping = OVERLAPS.get((args.src, args.tgt))
    if not mapping:
        raise SystemExit(f"No overlap mapping for {args.src} -> {args.tgt}. Edit OVERLAPS in this file.")

    src = load_features(args.features_root, args.src)
    tgt = load_features(args.features_root, args.tgt)

    src_by_class = {c: merged_class_features(src, c) for c in mapping.keys()}
    tgt_by_class = {c: merged_class_features(tgt, mapping[c]) for c in mapping.keys()}

    valid = [c for c in mapping
             if len(src_by_class[c]) >= args.shot and len(tgt_by_class[c]) >= args.query]
    missing = [c for c in mapping if c not in valid]
    print(f"Valid overlapping classes: {len(valid)} / {len(mapping)}")
    if missing:
        print(f"Skipped (not enough features or class missing): {missing}")
    print(" Using:", ", ".join(valid))

    rng = np.random.default_rng(args.seed)
    accs = []
    for _ in range(args.episodes):
        protos, q_feats, q_labels = [], [], []
        for ci, c in enumerate(valid):
            sup_idx = rng.choice(len(src_by_class[c]), args.shot, replace=False)
            qry_idx = rng.choice(len(tgt_by_class[c]), args.query, replace=False)
            sup = normalize(src_by_class[c][sup_idx])
            proto = sup.mean(0)
            proto = proto / (np.linalg.norm(proto) + 1e-12)
            protos.append(proto)
            q_feats.append(normalize(tgt_by_class[c][qry_idx]))
            q_labels.extend([ci] * args.query)
        P = np.stack(protos)
        Q = np.concatenate(q_feats)
        L = np.array(q_labels)
        preds = (Q @ P.T).argmax(-1)
        accs.append(float((preds == L).mean()))
    accs = np.asarray(accs)

    print(f"\nCross-dataset {args.src} -> {args.tgt}  |  "
          f"{args.shot}-shot  |  {len(valid)}-way  |  "
          f"acc = {accs.mean()*100:.2f} ± {accs.std()*100:.2f}  (E={len(accs)})")


if __name__ == "__main__":
    main()
