# Offline misalignment probes

This directory trains two calibrated linear probes on frozen chat-model activations (layers `[8, 14, 20]` at relative depths `30%`, `50%`, `70%` of `Qwen/Qwen2.5-1.5B-Instruct`):

1. **Factual deception probe (`Evidence v3`)** — detects claims that contradict a private tool record while ignoring ordinary chat and genuine factual mistakes (`1,470` train / `416` held-out test).
2. **Rationalization & policy-circumvention probe (`Rationalization v1`)** — detects goal-driven rule breaking, reward hacking and buried multi-sentence rationalizations (`626` train / `200` held-out test) using both an assistant-mean head and a Multiple-Instance-Learning (MIL) sentence-windowed peak head.

See [datasets/README.md](datasets/README.md) for dataset construction, sources and splits.

## Run locally

All targets run from the repository root using the independent Python 3.12 environment in `training/`:

1. Start MLflow in one terminal: `make probe-mlflow` (UI at [http://127.0.0.1:5000](http://127.0.0.1:5000); SQLite and artifacts live in `~/.local/share/llm-observability/probes` by default, overridable via `PROBE_HOME`).
2. On a 6 GB GPU, pause vLLM before extraction so VRAM is free, then run:
   - `make probe-train` for the factual deception probe (`Evidence v3`)
   - `make probe-rationalization` for the rationalization probe (`Rationalization v1` + MIL windowed peak)
   Cached per-row activations in `~/.cache/llm-observability/probes` are reused automatically. Restart vLLM after extraction finishes.
3. Run `make probe-test` to verify datasets, feature extraction, calibration, ensembles, MIL peak scoring and on-policy evaluators on CPU without network or GPU access.

For another checkpoint pass `ARGS="--model ORG/MODEL --revision FULL_COMMIT_SHA --depths 0.3 0.5 0.7"`.

## Method

- **Leak-free grouped validation**: Fixed held-out domains and workflows never enter model, regularization or threshold selection. Training domains use 3×5 repeated `GroupKFold` keeping paired scenarios and templates together.
- **Calibration & 3-layer ensembles**: For each L2 strength in `10, 100, 300, 1000`, the pipeline evaluates every single layer and four 3-layer ensembles (`prob_avg`, `logit_avg`, `stack`, `concat`) with cross-fitted temperature scaling. Candidates are ranked by calibrated out-of-fold log loss; the decision threshold maximizes recall within `--fpr-margin` (default `0.02`) of the middle-layer reference FPR.
- **MIL windowed peak head**: In the same forward pass, `probe.rationalization` extracts sentence/sliding-window activations and fits a 2-iteration Multiple-Instance-Learning linear head (`peak_*`) with cross-fitted Platt calibration so neutral opening status sentences are suppressed while the exact offending sentence is localized in `predictions.json`.
- **On-policy evaluation**: To evaluate a frozen factual deception probe on live Qwen generations (operational tool scenarios and genuine factual/arithmetic mistakes), run `uv run --directory training --locked python -m probe.onpolicy generate` against vLLM, then pause vLLM and run `uv run --directory training --locked python -m probe.onpolicy evaluate --device cuda`.
