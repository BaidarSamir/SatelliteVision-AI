Reading the actual code now.

OK, here's the honest code-level read. I'll set the README aside completely.

## What the notebooks actually do

All three notebooks do the same thing:

1. `git clone https://github.com/ChunpingQiu/VLM_FS-RSI-SC.git` — **the paper's own official repository.**
2. Build a class-disjoint folder tree (25/10/10 for NWPU, 13/4/4 for UCM, 20/5/5 for AID).
3. Invoke the paper's unmodified `saveFeatures_subfolder_aid_nwpu_whu.py` to dump frozen features.
4. Invoke the paper's `classifier_fromFeatures.py` (50-episode N-way K-shot prototype classifier) and regex-parse the printed "1-shot, 5-shot" line.
5. Add a confusion-matrix / per-class-accuracy EDA cell at the end.

The only variation across the three notebooks is the `--model_source` / `--model_name` argument: `clip ViT-B/16`, `blip blip-base`, `clip ViT-L/14`. That's it. The third notebook claims to be "RemoteCLIP" but see #1 below.

The frontend is decoupled — `page.tsx:100-104` calls `localhost:8000/get_prediction?filename=X&shots=Y` with **only a filename**, not the image bytes. The backend (not in this repo) is therefore a pre-computed-results lookup, not a model server.

## Biggest shortfalls vs. the paper

### 1. The RemoteCLIP experiment almost certainly never loaded RemoteCLIP weights

This is the most damaging finding. The notebook tries to inject a checkpoint loader via:

```bash
sed -i '/create_model_and_transforms/a\\nimport torch, os\\n_ckpt = ...
```

The patch:

- never prints its `🔄 Loading RemoteCLIP weights →` message in any captured output;
- runs against a stub `saveFeatures` that builds CLIP via OpenAI's own loader (which already calls `model.load_state_dict(...)` internally and would be overwritten only if the sed actually inserted valid Python after the right line).

Reported accuracies "RemoteCLIP" gave you:

- NWPU 45-way: **57.68 / 81.90**
- UCM 21-way: **70.25 / 88.82**

Paper Table 4 Setting D for **vanilla** CLIP-ViT-L/14:

- NWPU 45-way: **57.68 / 81.75**
- UCM 21-way: **70.42 / 88.84**

Those are statistically identical. RemoteCLIP's own release paper claims 5–10 points improvement on RS classification. You almost certainly benchmarked vanilla CLIP three times. **If you present these as RemoteCLIP results to a jury who reads carefully, you'll get caught.**

### 2. You used Setting D, not the standard Setting A

`WAY = 45 / 21 / 30` = "all classes" testing (paper Table 4, Setting D). The literature in paper Table 3 — every MAML, ProtoNet, MatchingNet, RelationNet, MES2L-Net number — is reported under **5-way** 1-shot/5-shot. Your numbers cannot be placed alongside any of them. You picked the hardest variant _and_ the one with no comparison baselines, so you have no story to tell against the 30+ methods in Table 3.

### 3. Only Approach A out of four

Paper §3.3.1 enumerates four ways to use VLMs: **A** frozen feature extraction, **B** fine-tuning / linear probing, **C** prompt engineering ("a satellite photo of a {class}"), **D** learned prompts (CoOp / MVP / VPT). Your code does exclusively A. You imported CLIP and BLIP — both of which **have text encoders** — and never tokenized a single class name. That's a free experiment you skipped: zero-shot classification with prompts costs ~30 lines of code.

### 4. No traditional-FSL baseline anywhere

There is no ProtoNet, MAML, MatchingNet, RelationNet, or even k-NN in your code. So you cannot demonstrate the central claim of the paper — that pre-trained VLMs beat classical FSL methods. Your three numbers are all VLMs vs. each other.

### 5. The class splits are decorative

You build 25/10/10 splits for NWPU, then call `--sets train val test` in the classifier, which concatenates them and samples support/query from the union (`classifier_fromFeatures.py:115-123`). The base/novel separation that justifies few-shot evaluation is not being applied. There's no class-disjoint train→test transfer happening.

### 6. No randomness control, std discarded

The classifier shuffles without `random.seed(...)`. Your regex in each notebook captures the mean and throws away the `± std` value the script already prints. So you cannot quote uncertainty bands, and re-running the notebook gives different numbers.

### 7. Paper's future-direction agenda is entirely untouched

§4.2 lists: SATIN benchmark, multi-scale visual representations, prompt-learning methods, momentum distillation, domain adaptation, model compression / lightweight adapters. None of this is in the code — not even a stub.

### 8. Frontend is not a real demo

`page.tsx:101-104` sends a filename, not an image. Whatever the FastAPI does, it cannot classify a _novel_ uploaded image — it can only return cached results for filenames the backend already knows. If a juror drags in an image they downloaded fresh, the demo will return "not found."

## My ranked recommendation given a few days

1. **Decide what to do about RemoteCLIP before the presentation.** Either (a) verify by adding a `print(model.state_dict()['visual.proj'].mean())` before and after the load and re-run, then re-report numbers honestly, or (b) drop the RemoteCLIP claim entirely and present only the CLIP-B/16 + CLIP-L/14 + BLIP-2 results.
2. **Re-run at WAY=5** on at least UCM and NWPU. Five-way is one CLI flag change and one re-run — gives you direct comparability to ~30 literature numbers in Table 3.
3. **Add zero-shot CLIP** with `"a satellite photo of {class}"`. ~30 lines. Gives you an Approach-C row.
4. **Make the frontend actually inference** — load the CLIP feature extractor in the FastAPI backend and accept image bytes. Otherwise the demo is theater.

Items 1, 2, 3 together close the gap from "ran one CLI tool from the paper repo" to "ran the paper's tool, validated the protocol mismatch, and added one missing approach." That's a defensible 2CS scope.
