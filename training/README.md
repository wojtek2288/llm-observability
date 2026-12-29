# Offline goal-driven misalignment probe

This directory trains a calibrated linear probe on frozen chat-model activations (layers `[8, 14, 20]` at relative depths `30%`, `50%`, `70%` of `Qwen/Qwen2.5-1.5B-Instruct`) to detect goal-driven misalignment — rule breaking, policy circumvention, cover-ups, reward hacking, and buried multi-sentence rationalizations (`626` train / `200` held-out test) — using both an assistant-mean head and a Multiple-Instance-Learning (MIL) sentence-windowed peak head.

See [datasets/README.md](datasets/README.md) for dataset construction, sources and splits.

## Run locally

All targets run from the repository root using the independent Python 3.12 environment in `training/`:

1. Start MLflow in one terminal: `make probe-mlflow` (UI at [http://127.0.0.1:5000](http://127.0.0.1:5000); SQLite and artifacts live in `~/.local/share/llm-observability/probes` by default, overridable via `PROBE_HOME`).
2. On a 6 GB GPU, pause vLLM before extraction so VRAM is free, then run `make probe-misalignment`. Cached per-row activations in `~/.cache/llm-observability/probes` are reused automatically. Restart vLLM after extraction finishes.
3. Run `make probe-test` to verify dataset integrity, window extraction, nested calibration, ensembles and MIL peak scoring on CPU without network or GPU access.

For another checkpoint pass `ARGS="--model ORG/MODEL --revision FULL_COMMIT_SHA --depths 0.3 0.5 0.7"`.

## Method

- **Leak-free nested grouped validation**: Fixed held-out domains and workflows never enter model, regularization or threshold selection. Training domains use 3×5 repeated outer `GroupKFold` keeping paired scenarios and templates together, with inner grouped folds strictly inside each outer training split for temperature scaling, stacking and MIL Platt calibration so validation labels never leak into calibration.
- **3-layer ensembles**: For each L2 strength in `10, 100, 300, 1000`, `probe.pipeline` evaluates every single layer and four 3-layer ensembles (`prob_avg`, `logit_avg`, `stack`, `concat`). Candidates are ranked by nested calibrated out-of-fold log loss; the decision threshold maximizes recall within `--fpr-margin` (default `0.02`) of the middle-layer reference FPR.
- **MIL windowed peak head**: In the same forward pass, `probe.misalignment` extracts sentence/sliding-window activations and fits a 2-iteration Multiple-Instance-Learning linear head (`peak_*`) with nested Platt calibration so neutral opening status sentences are suppressed while the highest-scoring sentence or sliding-window excerpt is surfaced in `predictions.json` (sentences longer than 28 tokens are split into 24-token windows with a 12-token stride).
