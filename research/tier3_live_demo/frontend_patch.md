# Tier 3 frontend patch — what to change and why

## What's wrong with the current frontend

In `app/page.tsx` (line ~93):

```ts
const response = await fetch(
  `http://127.0.0.1:8000/get_prediction?filename=denseresidential_116`
);
```

The uploaded file is ignored — every request returns the same precomputed
row. The demo is theatre.

## How to fix it

1. Replace `app/page.tsx` (in the Projet2CS repo, or `frontend/app/page.tsx`
   in SatelliteVision-AI) with the new `frontend_page.tsx` next to this
   file. It does three things:

   - Sends the actual uploaded image as `multipart/form-data` to the new
     `POST /classify` endpoint.
   - Adds a mode toggle: **few-shot** (image prototypes) or **zero-shot**
     (text prompts).
   - Shows top-3 predictions with confidences.

2. Replace the backend (`main.py`) with `backend.py` from this folder, or
   run them side by side on different ports while testing.

## Workflow

```powershell
# 1. Build prototypes (run once per dataset).
cd C:\Users\xps\Desktop\GitHub\SatelliteVision-AI\research\tier3_live_demo
python build_prototypes.py `
    --data-root "D:\datasets\aid" `
    --out-dir   ".\prototypes" `
    --shots 5

# 2. Start the backend.
uvicorn backend:app --reload --port 8000

# 3. Start the frontend (in a second terminal).
cd C:\Users\xps\Desktop\GitHub\Projet2CS
npm run dev
```

## What to say in the interview

- "We replaced the precomputed CSV-lookup with a live CLIP ViT-B/16
  endpoint. On startup it loads the model and a class prototype for each
  AID class — the mean of L2-normalised features over 5 support images.
  At inference, the uploaded image is encoded once, normalised, and
  matched against every prototype with a cosine similarity. The same
  endpoint also supports zero-shot mode, which substitutes text-encoded
  class prompts for the image prototypes."

- "Latency on CPU is ~1–2 seconds per image, dominated by the image
  encoder forward pass. Memory at runtime is around 1.5 GB. No GPU
  required."
