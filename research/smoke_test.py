"""Quick smoke test for the numerical FSL pipeline.

Doesn't download or load CLIP. It synthesises a tiny feature dataset on
disk, runs episodic_eval inline, and verifies the result beats chance.
This catches typos and import-path bugs before you point the scripts at
real data.

Modules that need torch/open_clip/PIL (clip_loader, encode) are checked
only via py_compile so the test runs even if those libs aren't installed
yet. Those will fail loudly the first time you actually call into them.

Run:
    python smoke_test.py
"""
from __future__ import annotations
import sys
import py_compile
import tempfile
import importlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def check_pure_python_imports():
    print("[1] Importing pure-python modules (no torch needed)…")
    for mod in ["shared.feature_io",
                "tier1_episodic_eval.episodic_eval",
                "tier4_differentiator.cross_dataset",
                "tier4_differentiator.tsne_features"]:
        importlib.import_module(mod)
    print("    OK")


def check_torch_modules_compile():
    print("[2] Syntax-checking torch-dependent modules…")
    files = [
        ROOT / "shared" / "clip_loader.py",
        ROOT / "shared" / "encode.py",
        ROOT / "tier1_episodic_eval" / "extract_features.py",
        ROOT / "tier2_zeroshot" / "zeroshot_clip.py",
        ROOT / "tier3_live_demo" / "build_prototypes.py",
        ROOT / "tier3_live_demo" / "backend.py",
    ]
    for f in files:
        py_compile.compile(str(f), doraise=True)
    print(f"    OK ({len(files)} files)")


def check_episodic_eval(tmp: Path):
    print("[3] Synthetic 6-class dataset → 5-way 1-shot eval…")
    feats_root = tmp / "features"
    dataset = "fake_ds"
    rng = np.random.default_rng(0)

    for split in ["train", "val", "test"]:
        for ci in range(6):
            d = feats_root / dataset / split / f"class_{ci}"
            d.mkdir(parents=True, exist_ok=True)
            class_mean = rng.normal(scale=2.0, size=64)
            for j in range(15 if split == "train" else 8):
                v = class_mean + rng.normal(scale=0.5, size=64)
                np.save(d / f"img_{j:03d}.npy", v.astype(np.float32))

    from shared.feature_io import load_features, all_classes
    f = load_features(feats_root, dataset)
    assert set(f.keys()) == {"train", "val", "test"}
    assert len(all_classes(f)) == 6

    from tier1_episodic_eval.episodic_eval import run_episode
    pool = all_classes(f)
    fbc = {c: np.concatenate([sd[c] for sd in f.values() if c in sd]) for c in pool}
    accs = []
    for _ in range(50):
        a = run_episode(pool, fbc, way=5, shot=1, query=10, rng=rng)
        if a is not None:
            accs.append(a)
    mean = float(np.mean(accs))
    print(f"    50 episodes  acc = {mean*100:.1f}% ± {np.std(accs)*100:.1f}%  "
          f"(chance = 20%)")
    assert mean > 0.30, "Cosine-sim FSL on linearly-separable synthetic data should beat 30%"


def main():
    check_pure_python_imports()
    check_torch_modules_compile()
    with tempfile.TemporaryDirectory() as td:
        check_episodic_eval(Path(td))
    print("\nSmoke test PASSED.")
    print("Note: this does NOT load CLIP or test the live backend.")


if __name__ == "__main__":
    main()
