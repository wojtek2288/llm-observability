# llm-observability

Async telemetry proxy and white-box interpretability toolkit for OpenAI-compatible local LLM servers (`llama.cpp`, `vLLM`).

## Architecture

- `src/llm_observability/domain/`: Slotted frozen dataclasses for token events, logprobs, stream context, metrics, summaries, and anomaly events.
- `src/llm_observability/proxy/`: Zero-blocking FastAPI + `httpx` streaming proxy (`app.py`), incremental byte-level SSE decoder with `orjson` (`sse.py`), and pooled upstream client (`upstream.py`).
- `src/llm_observability/metrics/`: Composable per-stream `TokenMetric` protocol, `MetricPipeline`, built-in `LatencyMetric` (TTFT, TPOT, proxy overhead), and `EntropyMetric` (top-k Shannon entropy, surprisal, perplexity, top-k probability mass).
- `src/llm_observability/telemetry/`: Non-blocking bounded `AsyncTelemetryDispatcher` and `TelemetrySink` implementations (`NoopSink`, `InMemorySink`, `StructuredLogSink`).
- `src/llm_observability/inspector/`: Cold-path `AnomalyTrigger`, `EntropySpikeTrigger`, and non-blocking `InspectionQueue` seam for deep white-box inspection workers.
- `benchmarks/bench_hotpath.py`: Hot-path micro-benchmark validating `< 0.1 ms / token` p99 proxy overhead.

## Quickstart

Start the proxy against a local `llama.cpp` server on `http://127.0.0.1:8080`:

```bash
uv sync
make run
```

Check health and models:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
```

Run a streaming completion with logprobs and experiment tags:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-LLM-Obs-Tag-Quant: Q4_K_M" \
  -d '{
    "model": "Qwen3.5-4B-Q4_K_M.gguf",
    "messages": [{"role": "user", "content": "Say hello in one word."}],
    "max_tokens": 16,
    "stream": true,
    "logprobs": true,
    "top_logprobs": 5
  }'
```

## Configuration

Nested environment variables use the `LLM_OBS_` prefix and `__` delimiter:

| Variable | Default |
| --- | --- |
| `LLM_OBS_SERVER__HOST` | `127.0.0.1` |
| `LLM_OBS_SERVER__PORT` | `8000` |
| `LLM_OBS_UPSTREAM__BASE_URL` | `http://127.0.0.1:8080` |
| `LLM_OBS_UPSTREAM__TIMEOUT_SECONDS` | `120.0` |
| `LLM_OBS_TELEMETRY__QUEUE_MAXSIZE` | `8192` |
| `LLM_OBS_TELEMETRY__EMIT_STRUCTURED_LOGS` | `false` |
| `LLM_OBS_TELEMETRY__ENTROPY_SPIKE_THRESHOLD` | `null` |

## Development

```bash
make format
make check
```

## Parallel Worktrees

Each linked worktree bootstraps in under a second with an isolated `.venv` (via offline-first `uv sync` hardlinks), copied `.mypy_cache`/`.ruff_cache` (no SQLite lock contention), inherited `.env` settings, and a deterministic collision-free `LLM_OBS_SERVER__PORT` (`8100`–`8999`):

```bash
make wt-new BRANCH=feature/my-change
make wt-list
make wt-port
make wt-rm TARGET=feature/my-change DELETE_BRANCH=1
make wt-clean
make wt-prune
```

Inside an existing worktree, bootstrap it with:

```bash
make wt-setup
```

`make wt-setup` also enables `.githooks/post-merge` and `fetch.prune`, and automatically removes clean linked worktrees whose branches are merged or gone on `origin` without touching active or dirty worktrees. Run `make wt-clean DRY_RUN=1` to preview cleanup candidates.

Set `LLM_OBS_WORKTREE_DIR` to customize where `make wt-new` creates worktrees (defaults to `../.worktrees/llm-observability/<branch>`).
