# Research speedrun — SatelliteVision AI

Code for the four tiers of work that close the gap between the existing
project and the survey paper (Qiu et al. 2024, ISPRS).

## Folder layout

```
research/
├── requirements.txt              # python deps (CPU build, weak-PC friendly)
├── shared/
│   └── feature_io.py             # loads features in the survey-authors' format
├── tier1_episodic_eval/          # 5-way K-shot evaluation (300 episodes)
│   ├── episodic_eval.py
│   └── extract_features.py       # only if you don't already have .npy features
├── tier2_zeroshot/               # zero-shot CLIP (paper Approach C)
│   └── zeroshot_clip.py
├── tier3_live_demo/              # real CLIP backend, kills the fake demo
│   ├── build_prototypes.py
│   ├── backend.py
│   ├── frontend_page.tsx         # drop-in replacement for app/page.tsx
│   └── frontend_patch.md         # what changes and why
└── tier4_differentiator/         # pick ONE: cross-dataset OR t-SNE
    ├── cross_dataset.py
    └── tsne_features.py
```

## Setup

```powershell
cd C:\Users\xps\Desktop\GitHub\SatelliteVision-AI\research
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Where do the features come from?

The survey-authors' pipeline (`saveFeatures_subfolder_aid_nwpu_whu.py`)
produces one `.npy` per image at:

```
<features_root>/<dataset>/<split>/<class>/<image>.npy
```

You already produced these on Kaggle. **Download them locally** before
running tier 1 / tier 4 (they're small — a few hundred MB total).
Alternatively, run `tier1_episodic_eval/extract_features.py` on a subset
locally with CLIP ViT-B/16 (slower on a weak CPU, but fine for UCM).

Tier 2 and tier 3 need **raw images**, not features — point them at
the dataset folders you already have.

## Speedrun order

| Tier | Task                             | Time   | What it proves                                  |
|------|----------------------------------|--------|-------------------------------------------------|
| T1   | 5-way episodic eval, 3 backbones | 3-4h   | Numbers comparable to paper Table 3              |
| T2   | Zero-shot CLIP                   | 1-2h   | Adds Approach C to your story                    |
| T3   | Live CLIP backend                | 3h     | Demo is no longer fake                           |
| T4   | Pick one differentiator          | 2-3h   | Something the paper doesn't already report       |
