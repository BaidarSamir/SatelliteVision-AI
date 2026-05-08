"""Live CLIP backend for SatelliteVision AI.

Loads CLIP ViT-B/16 and a set of precomputed class prototypes once at
startup. On POST /classify with an uploaded image:

    1. Encode the image with CLIP.
    2. Compute cosine similarity to every class prototype.
    3. Return top-3 classes with softmax confidences.

Two modes:
    mode=fewshot  (default) — image prototypes built from real support images.
    mode=zeroshot           — text prototypes from class names + prompt templates.

This replaces the fake CSV-lookup `main.py`. Build prototypes first via
`build_prototypes.py`.

Run:
    uvicorn backend:app --reload --port 8000

Environment overrides:
    PROTO_DIR        path to prototype .npy files          (default: ./prototypes)
    CLIP_MODEL       open_clip model name                  (default: ViT-B-16)
    CLIP_PRETRAINED  open_clip pretrained tag              (default: laion2b_s34b_b88k)
    DEVICE           torch device                          (default: cpu)
    REMOTECLIP_CKPT  optional path to a Remote-CLIP .pt    (default: unset)
    CORS_ORIGINS     comma-separated list of allowed origins
                     ("*" allows all — dev only)           (default: http://localhost:3000)
"""
from __future__ import annotations
import io
import os
import sys
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Dict, Any

import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Make the shared/ package importable when running `uvicorn backend:app`
# from inside research/tier3_live_demo/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.clip_loader import load_clip  # noqa: E402

# ---------- configuration ---------------------------------------------------

PROTO_DIR = Path(os.environ.get("PROTO_DIR", "prototypes"))
MODEL_NAME = os.environ.get("CLIP_MODEL", "ViT-B-16")
PRETRAINED = os.environ.get("CLIP_PRETRAINED", "laion2b_s34b_b88k")
DEVICE = os.environ.get("DEVICE", "cpu")
REMOTECLIP_CKPT = os.environ.get("REMOTECLIP_CKPT") or None
CORS_ORIGINS = [s.strip() for s in os.environ.get(
    "CORS_ORIGINS", "http://localhost:3000").split(",") if s.strip()]

TEXT_TEMPLATES = [
    "a satellite photo of a {}.",
    "an aerial photo of a {}.",
    "a satellite image of {}.",
    "aerial imagery of {}.",
    "a remote sensing image of a {}.",
]
TEMPERATURE = 0.07  # CLIP-style sharpness

# ---------- module-level state ---------------------------------------------

state: Dict[str, Any] = {}


def humanize(c: str) -> str:
    return c.replace("_", " ").replace("-", " ").lower().strip()


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[startup] Loading {MODEL_NAME} ({PRETRAINED}) on {DEVICE}…")
    model, preprocess, tokenizer = load_clip(
        model_name=MODEL_NAME, pretrained=PRETRAINED,
        remoteclip_ckpt=REMOTECLIP_CKPT, device=DEVICE,
    )

    proto_dir = PROTO_DIR.resolve()
    proto_files = sorted(proto_dir.glob("*.npy"))
    if not proto_files:
        raise RuntimeError(
            f"No prototypes found in {proto_dir}. Run build_prototypes.py first."
        )
    classes = [p.stem for p in proto_files]
    img_protos = np.stack([np.load(p) for p in proto_files]).astype(np.float32)

    print("[startup] Building text prototypes (zero-shot mode)…")
    text_protos_list = []
    with torch.no_grad():
        for c in classes:
            tok = tokenizer([t.format(humanize(c)) for t in TEXT_TEMPLATES]).to(DEVICE)
            f = model.encode_text(tok).float()
            f = f / f.norm(dim=-1, keepdim=True)
            tp = f.mean(dim=0)
            tp = tp / tp.norm()
            text_protos_list.append(tp.cpu().numpy())
    text_protos = np.stack(text_protos_list).astype(np.float32)

    state.update(
        model=model,
        preprocess=preprocess,
        classes=classes,
        img_protos=img_protos,
        text_protos=text_protos,
    )
    print(f"[startup] Ready. {len(classes)} classes loaded from {proto_dir}.")
    yield
    state.clear()


app = FastAPI(title="SatelliteVision AI — Live CLIP", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "model": MODEL_NAME,
        "pretrained": PRETRAINED,
        "device": DEVICE,
        "n_classes": len(state.get("classes", [])),
        "endpoints": {
            "GET /classes": "list class names",
            "POST /classify": "form-data: file (image), mode=fewshot|zeroshot",
        },
    }


@app.get("/classes")
def get_classes():
    return {"classes": state["classes"]}


@app.post("/classify")
async def classify(file: UploadFile = File(...), mode: str = Form("fewshot")):
    if mode not in ("fewshot", "zeroshot"):
        raise HTTPException(400, "mode must be 'fewshot' or 'zeroshot'")
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Could not read image: {e}")

    x = state["preprocess"](img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        f = state["model"].encode_image(x).float()
        f = f / f.norm(dim=-1, keepdim=True)
    f = f.cpu().numpy().squeeze().astype(np.float32)

    protos = state["img_protos"] if mode == "fewshot" else state["text_protos"]
    sims = protos @ f                                    # (C,)
    s = sims / TEMPERATURE
    s = s - s.max()                                      # numerical stability
    probs = np.exp(s)
    probs /= probs.sum()

    order = np.argsort(-probs)[:3]
    classes = state["classes"]
    return {
        "filename": file.filename,
        "mode": mode,
        "predicted_class": classes[int(order[0])],
        "confidence": float(probs[order[0]]),
        "top3": [
            {"class": classes[int(i)], "confidence": float(probs[i])}
            for i in order
        ],
    }
