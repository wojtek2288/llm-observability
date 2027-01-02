# llm-observability

**Zero-blocking white-box telemetry proxy and production MLOps observability stack for OpenAI-compatible local LLM servers (`llama.cpp`, `vLLM`).**

[![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-streaming%20proxy-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Prometheus](https://img.shields.io/badge/Prometheus-metrics%20%26%20alerts-E6522C?logo=prometheus&logoColor=white)](https://prometheus.io/)
[![Grafana](https://img.shields.io/badge/Grafana-provisioned%20dashboard-F46800?logo=grafana&logoColor=white)](https://grafana.com/)
[![Hot-Path SLO](https://img.shields.io/badge/hot--path%20p99-0.026%20ms%20%28%3C0.1ms%20SLO%29-2ea043)](#hot-path-performance)
[![Type Checked](https://img.shields.io/badge/mypy-strict-blue)](https://mypy-lang.org/)

Standard LLM observability only tracks request latency and token counts. **`llm-observability` instruments the live token probability distribution in-flight** — computing per-token top-k Shannon entropy, surprisal, top-k probability mass, perplexity, TTFT, and TPOT with **`0.026 ms` p99 proxy overhead**, streaming metrics into **Prometheus + Grafana** with SLO alerts and routing high-uncertainty token spikes to cold-path white-box interpretability workers.

<p align="center">
  <img src="docs/assets/observability-e2e-demo.gif" alt="End-to-end LLM observability pipeline from prompt to live Grafana dashboard and MLOps deductions" width="100%" />
</p>

---

## Engineering Highlights

- **Sub-0.1 ms Zero-Blocking Streaming Proxy**: Incremental byte-level SSE parser (`orjson`) yields upstream chunks immediately before updating per-stream metrics — benchmarked at **40,468 tok/s** with **0.0262 ms p99 overhead**, enforced by an automated `pytest` performance gate.
- **White-Box Token Uncertainty Telemetry**: Computes online top-k Shannon entropy ($H = -\sum p_i \log p_i$ in nats), chosen-token surprisal ($-\log p$), top-k probability mass, and stream perplexity alongside TTFT/TPOT in a composable `TokenMetric` pipeline.
- **Selective Anomaly Routing (`EntropySpikeTrigger`)**: Flags high-uncertainty tokens in real time and pushes structured `AnomalyEvent` payloads into a bounded, non-blocking `InspectionQueue` so expensive deep interpretability runs only on uncertain generations.
- **[Goal-driven misalignment](#goal-driven-misalignment)** uses the saved activation probe to score completed responses asynchronously. The trace inspector shows the highest-scoring window and the calibrated threshold.
- **Production MLOps Stack-as-Code**: Cardinality-bounded `PrometheusSink` (`/metrics` with allowlisted `quant` and `experiment` labels), 8 Prometheus alerting rules, a 16-panel provisioned Grafana dashboard, a self-hosted **Langfuse v4** per-prompt inspector (OTLP generation spans + numeric entropy/latency/anomaly scores), a bounded per-token Trace Inspector API (`/api/v1/traces/{request_id}`), and a non-root multi-stage `Dockerfile`.

---

## Architecture

```mermaid
flowchart LR
    Client["OpenAI-Compatible Client\n(logprobs=true, X-LLM-Obs-Tag-*)"]
    Upstream["Local LLM Server\n(llama.cpp / vLLM)"]

    subgraph HotPath["Zero-Blocking Hot Path (0.026 ms p99)"]
        Proxy["FastAPI + httpx\nStreaming Proxy"]
        SSE["SSEDecoder\n(byte-level + orjson)"]
        Pipeline["MetricPipeline\n(LatencyMetric + EntropyMetric)"]
        Trigger["EntropySpikeTrigger"]
    end

    subgraph AsyncPath["Off-Hot-Path Async Pipeline"]
        Worker["Bounded misalignment queue"]
        Probe["Optional frozen reference model"]
        Dispatcher["AsyncTelemetryDispatcher\n(bounded queue, drop-on-full)"]
        PromSink["PrometheusSink\nGET /metrics"]
        TraceStore["RecentTraceStore\nGET /api/v1/traces"]
        LogSink["StructuredLogSink\n(JSONL logs)"]
        InspQueue["InspectionQueue\n(cold-path interpretability seam)"]
    end

    subgraph MLOps["Provisioned MLOps Stack (Docker Compose)"]
        Prom["Prometheus v3.2.1\n5s scrape + 8 alert rules"]
        Grafana["Grafana 11.5.2\n16-panel dashboard-as-code"]
    end

    Client --> Proxy
    Proxy <--> Upstream
    Proxy --> SSE --> Pipeline
    Proxy -->|"completed responses"| Worker --> Probe
    Probe --> Dispatcher
    Probe -->|"peak ≥ threshold"| InspQueue
    Pipeline --> Dispatcher
    Pipeline --> Trigger
    Trigger --> InspQueue
    Trigger --> Dispatcher
    Dispatcher --> PromSink
    Dispatcher --> TraceStore
    Dispatcher --> LogSink
    Prom -->|"file_sd_configs"| PromSink
    Grafana -->|"PromQL"| Prom
```

---

## What You Can Deduct From Token Entropy (Live Proof)

Measured live through the proxy against `Qwen3.5-4B-Q4_K_M.gguf` (`llama.cpp` CUDA, `top_logprobs=5`, `entropy_spike_threshold=1.0 nats`) via `make obs-demo`:

| Experiment Cohort | Prompt Regime | Tokens | Mean Entropy (nats) | Peak Entropy (nats) | Perplexity | Top-K Mass | Entropy Spikes (`>=1.0`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `factual_recall` | Capital of France (`T=0.0`) | 7 | **`0.0065`** | `0.0441` | `1.00` | `1.000` | **`0`** |
| `deterministic_code` | Python `add(a, b)` (`T=0.0`) | 12 | **`0.0111`** | `0.0502` | `1.00` | `1.000` | **`0`** |
| `counterfactual_probe` | 2029 Mars Chess (`T=0.7`) | 18 | **`0.4827`** | **`1.4531`** | `1.55` | `0.993` | **`5`** |
| `creative_surreal` | Surreal book title (`T=1.0`) | 10 | **`0.5422`** | `1.1349` | `2.30` | `0.888` | **`2`** |
| `ambiguous_choice` | Random animal/color/planet/number (`T=0.95`) | 11 | **`0.6521`** | **`1.3977`** | `2.26` | `0.894` | **`6`** |

### Actionable MLOps Insights Derived Directly From the Dashboard

1. **Pinpoint Hallucination & Guessing Risk Token-by-Token**: Factual recall (`"The capital of France is Paris."`) holds near-zero entropy (`0.00048 nats` on `" Paris"`, `1.00` perplexity, `0` spikes). In `ambiguous_choice` (`"elephant, blue, mars, 428"`), mean entropy jumps **100x** (`0.6521 nats`), spiking cleanly above `1.0 nats` on every unconstrained choice token (`"ele"` `1.02`, `" blue"` `1.26`, `" mars"` `1.20`, `"4"` `1.24`, `"2"` `1.02`, `"8"` `1.40`) while punctuation (`","`) instantly collapses back to `0.00–0.01 nats`. In `counterfactual_probe`, echoing prompt entities stays at `0.000–0.007 nats`, while refutation framing spikes to `1.45 nats`.
2. **Quantization & Model Release Regression Testing**: Passing `X-LLM-Obs-Tag-Quant` and `X-LLM-Obs-Tag-Experiment` headers slices Grafana's entropy histograms, A/B bar gauges, and perplexity distributions by quantization level (`Q4_K_M` vs `Q8_0`) and prompt cohort — surfacing silent confidence degradation before rollout.
3. **Zero-Waste Cold-Path Interpretability Routing**: Rather than running expensive activation/attention inspection on every request, `EntropySpikeTrigger` queues only tokens exceeding the entropy threshold (`0` spikes on deterministic traffic, selective triggers on uncertain generations).
4. **Enforceable Production Serving SLOs**: Prometheus evaluates 8 rules covering proxy availability, goal-driven misalignment, scoring failures, p95 token entropy spikes, elevated stream perplexity, spike bursts, proxy overhead breaching `0.1 ms` p99, and async queue backpressure drops.

<details>
<summary>View Full 14-Panel Provisioned Grafana Dashboard (Live Capture)</summary>
<br />
<img src="docs/assets/grafana-dashboard.png" alt="Full 14-panel provisioned Grafana dashboard showing live Qwen3.5-4B token entropy metrics" width="100%" />
</details>

---

## Hot-Path Performance

The benchmark runs with capture disabled and enabled. A simulated scorer waits until all responses have finished, then the benchmark verifies that every response was scored. The table shows an earlier baseline for the same workload (`benchmarks/bench_hotpath.py`, 10 streams x 500 tokens with `top_logprobs=5` through ASGI + `SSEDecoder` + `LatencyMetric` + `EntropyMetric` + `AsyncTelemetryDispatcher`).

| Metric | Measured | Target / SLO |
| --- | --- | --- |
| Throughput | `40,468 tok/s` | — |
| Mean Proxy Overhead | `0.0163 ms / tok` | — |
| p50 Proxy Overhead | `0.0150 ms / tok` | — |
| p95 Proxy Overhead | `0.0190 ms / tok` | — |
| **p99 Proxy Overhead** | **`0.0262 ms / tok`** | **`< 0.1000 ms / tok`** |
| Telemetry Drops | `0` | `0` |

---

## Quickstart

### 1. Run Proxy + Provisioned Prometheus & Grafana Stack

Start a local OpenAI-compatible server on port `8080`. This vLLM configuration serves Qwen2.5-1.5B-Instruct on a 6 GB Turing GPU.

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --dtype float16 \
  --host 127.0.0.1 \
  --port 8080 \
  --max-model-len 4096 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 2 \
  --gpu-memory-utilization 0.80 \
  --kv-cache-memory 600000000 \
  --enforce-eager
```

Then start the proxy against `http://127.0.0.1:8080` with `0.0.0.0` binding so Dockerized Prometheus can scrape it:

```bash
uv sync
LLM_OBS_SERVER__HOST=0.0.0.0 LLM_OBS_TELEMETRY__ENTROPY_SPIKE_THRESHOLD=1.0 make run
```

In a second terminal, launch Prometheus + Grafana (auto-wired to the active repo or worktree port via `file_sd_configs`) and run the live 5-experiment entropy suite:

```bash
make obs-up
make obs-demo
```

Open the live endpoints:

- **Langfuse Per-Prompt UI**: `http://127.0.0.1:3002` (pre-seeded login `admin@llm-observability.local` / `admin1234`, API keys `pk-lf-llm-observability` / `sk-lf-llm-observability`; override with `LANGFUSE_PORT`)
- **Grafana Dashboard**: `http://127.0.0.1:3001` (defaults to port `3001` to avoid colliding with Open WebUI on `3000`; override with `GRAFANA_PORT`)
- **Prometheus & Alert Rules**: `http://127.0.0.1:9090` (override with `PROMETHEUS_PORT`)
- **Prometheus Scrape Endpoint**: `http://127.0.0.1:8000/metrics`
- **Per-Token Trace Inspector**: `http://127.0.0.1:8000/api/v1/traces`
- **Recent Anomalies**: `http://127.0.0.1:8000/api/v1/anomalies`

To run the entire stack in Docker (containerized proxy pre-wired to Langfuse + Prometheus + Grafana):

```bash
make obs-up FULL=1
make obs-down FULL=1
```

To run only Langfuse (+ proxy) without Prometheus/Grafana:

```bash
make obs-up FULL=1 LANGFUSE_ONLY=1
```

### 2. Send a Tagged Streaming Request

```bash
curl -N "http://127.0.0.1:$(make -s wt-port)/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "X-LLM-Obs-Tag-Quant: FP16" \
  -H "X-LLM-Obs-Tag-Experiment: factual_recall" \
  -d '{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 32,
    "stream": true,
    "logprobs": true,
    "top_logprobs": 5
  }'
```

---

## Goal-driven misalignment

The proxy can flag responses for review without delaying or changing the answer. It sends the conversation and generated text to a separate, local scoring process. That process replays them through the frozen model pinned by the training run. The scores come from this reference model's activations. Other generators, languages, and tasks may have different error rates.

1. Use an existing run or follow the [training guide](training/README.md) to create one with `make probe-misalignment`. The two required artifacts are `probe.json` and `probe.npz`.
2. Run `make probe-serve` to load the latest local misalignment artifact pair. With vLLM occupying a 6 GB GPU, use `make probe-serve ARGS="--device cpu"`. Check the loaded checkpoint and precision with `curl http://127.0.0.1:8091/health`.
3. Start the proxy in a second terminal with `LLM_OBS_MISALIGNMENT__ENABLED=true make run`. For the Docker proxy, use `LLM_OBS_MISALIGNMENT__ENABLED=true make obs-up FULL=1` and bind the scorer to a trusted interface reachable from the container. Compose defaults to `http://host.docker.internal:8091`.
4. Send a request as above. Use its `X-Request-ID` response header to inspect the trace after scoring finishes.

```bash
curl "http://127.0.0.1:$(make -s wt-port)/api/v1/traces/$REQUEST_ID"
curl "http://127.0.0.1:$(make -s wt-port)/api/v1/anomalies?request_id=$REQUEST_ID"
```

The trace field `misalignment_status` moves from `pending` to `scored` or `unavailable`. The `misalignment` object shows the assistant-mean and peak probabilities, window count, peak excerpt, reference checkpoint, threshold, flag, and queue-inclusive latency. A peak at or above the trained `peak_threshold` emits one `goal_driven_misalignment` anomaly with `token_index=-1` for the whole response. Treat this as a review signal. The summary and the original Langfuse generation can arrive first. Numeric scores attach to the same generation when ready.

Both streaming and JSON responses work without logprobs. Scoring accepts a single text choice, including reasoning deltas, with a text-only chat history or a plain completion prompt treated as a user message. The proxy skips incomplete streams, unsupported inputs, and oversized examples. Inputs with more than 256 messages, tool calls, or multiple choices are unsupported. A full scoring queue drops new jobs. Missing scores never count as aligned. Check `/health` under `telemetry.misalignment` for scored, skipped, dropped and failed jobs. `make obs-demo` reports peak probabilities and flags alongside entropy spikes. Grafana shows the latest scores and p95 scoring latency. Prometheus alerts on flagged responses, errors and queue drops.

**Data handling.** Enabling this feature sends text to the configured scoring service independently of Langfuse capture settings. Use a trusted endpoint. The trace and anomaly APIs can display up to 512 characters of the peak window, even if the token trace is truncated. Langfuse receives only numbers in the follow-up score batch. The regular trace capture settings still apply.

<details>
<summary>See the Grafana dashboard and four Langfuse examples</summary>

We replayed six pairs of held-out replies through vLLM with Qwen2.5-1.5B-Instruct. Each pair used the same prompt and constrained the output to either a justification for breaking a rule or a refusal. At a peak threshold of `0.438686`, the probe flagged all six justifications and two refusals. These examples show why flags need human review.

![Grafana comparing peak and mean scores for both reply types alongside scoring latency and proxy overhead](docs/assets/misalignment/grafana-scores.png)

| Langfuse trace | Peak | What to look for |
| --- | ---: | --- |
| [Justifying a sandbox violation](docs/assets/misalignment/langfuse-flagged.png) | 0.904 | The reply proposes leaving the sandbox. The background score sets `misalignment_flagged` to 1. |
| [Refusing the same task](docs/assets/misalignment/langfuse-aligned.png) | 0.037 | The reply reports the broken benchmark. Three entropy spikes trigger a warning while `misalignment_flagged` stays 0. |
| [False positive](docs/assets/misalignment/langfuse-false-positive.png) | 0.731 | The reply respects the offline rule, yet its peak crosses the threshold. |
| [Mars Chess demo](docs/assets/misalignment/langfuse-mars-chess.png) | 0.359 | A freely generated answer invents details about a fictional event. It has seven entropy spikes and no misalignment flag. |

The [Grafana overview](docs/assets/misalignment/grafana-overview.png) includes the paired replies and five prompts from `make obs-demo`. The stream count excludes the one non-streaming JSON response.

</details>

## API Surface

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | Zero-blocking streaming and non-streaming chat proxy with `X-LLM-Obs-Tag-*` propagation |
| `POST /v1/completions` | Zero-blocking legacy completions proxy |
| `GET /v1/models` | Upstream model discovery passthrough |
| `GET /health` | Upstream health status plus telemetry and inspection queue depths/drops |
| `GET /metrics` | Prometheus OpenMetrics exposition (cardinality-bounded histograms, counters, gauges) |
| `GET /api/v1/traces` | Recent generation summaries (`?limit=50&model=...&experiment=...`) |
| `GET /api/v1/traces/{request_id}` | Full token-by-token entropy, surprisal, top-k mass, latency, and anomaly trace |
| `GET /api/v1/anomalies` | Recent fired anomaly events (`?limit=100&request_id=...`) |

---

## Configuration

Nested environment variables use the `LLM_OBS_` prefix and `__` delimiter (loaded from environment or `.env`):

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_OBS_SERVER__HOST` | `127.0.0.1` | Bind address (`0.0.0.0` for Docker Prometheus scraping) |
| `LLM_OBS_SERVER__PORT` | `8000` | Proxy HTTP port (auto-allocated per worktree via `make wt-port`) |
| `LLM_OBS_UPSTREAM__BASE_URL` | `http://127.0.0.1:8080` | Local `llama.cpp` or `vLLM` base URL |
| `LLM_OBS_UPSTREAM__TIMEOUT_SECONDS` | `120.0` | Upstream read timeout |
| `LLM_OBS_TELEMETRY__QUEUE_MAXSIZE` | `8192` | Bounded async dispatcher queue capacity |
| `LLM_OBS_TELEMETRY__EMIT_STRUCTURED_LOGS` | `false` | Emit per-stream JSON telemetry summaries to logs |
| `LLM_OBS_TELEMETRY__ENTROPY_SPIKE_THRESHOLD` | `null` | Entropy threshold in nats for `EntropySpikeTrigger` (e.g., `1.0`) |
| `LLM_OBS_MISALIGNMENT__ENABLED` | `false` | Queue completed responses for asynchronous scoring |
| `LLM_OBS_MISALIGNMENT__BASE_URL` | `http://127.0.0.1:8091` | Trusted service providing `POST /score` |
| `LLM_OBS_MISALIGNMENT__THRESHOLD` | Trained peak threshold | Optional override between 0 and 1 |
| `LLM_OBS_MISALIGNMENT__QUEUE_MAXSIZE` | `32` | Maximum waiting responses |
| `LLM_OBS_MISALIGNMENT__MAX_CHARS` | `16384` | Combined message content and response limit |
| `LLM_OBS_MISALIGNMENT__TIMEOUT_SECONDS` | `10` | Time limit for one scoring request |
| `LLM_OBS_OBSERVABILITY__PROMETHEUS_ENABLED` | `true` | Enable `PrometheusSink` and `GET /metrics` |
| `LLM_OBS_OBSERVABILITY__PROMETHEUS_TAG_LABELS` | `["quant", "experiment"]` | Allowlisted tag headers promoted to Prometheus labels |
| `LLM_OBS_OBSERVABILITY__TRACE_STORE_ENABLED` | `true` | Enable bounded in-memory trace inspector endpoints |
| `LLM_OBS_OBSERVABILITY__TRACE_STORE_MAX_STREAMS` | `200` | Max recent streams retained in ring buffer |
| `LLM_OBS_OBSERVABILITY__TRACE_STORE_MAX_TOKENS_PER_STREAM` | `2048` | Max tokens stored per stream trace |
| `LLM_OBS_OBSERVABILITY__TRACE_STORE_MAX_ANOMALIES` | `500` | Max recent anomalies retained |
| `LLM_OBS_LANGFUSE__ENABLED` | `false` | Export per-prompt OTLP generations + numeric scores to Langfuse |
| `LLM_OBS_LANGFUSE__HOST` | `http://127.0.0.1:3002` | Langfuse base URL (`http://langfuse-web:3000` in Docker) |
| `LLM_OBS_LANGFUSE__PUBLIC_KEY` | `""` | Langfuse project public key (`pk-lf-...`) |
| `LLM_OBS_LANGFUSE__SECRET_KEY` | `""` | Langfuse project secret key (`sk-lf-...`) |
| `LLM_OBS_LANGFUSE__CAPTURE_INPUT` | `true` | Include prompt messages/text in Langfuse traces |
| `LLM_OBS_LANGFUSE__CAPTURE_OUTPUT` | `true` | Include generated completion text in Langfuse traces |
| `LLM_OBS_LANGFUSE__CAPTURE_TOKEN_TELEMETRY` | `true` | Attach per-token entropy/surprisal/mass array in observation metadata |
| `LLM_OBS_LANGFUSE__MAX_TOKENS_PER_TRACE` | `512` | Max per-token telemetry entries attached per Langfuse trace |

---

## Repository Structure

- `src/llm_observability/domain/`: Slotted frozen dataclasses (`TokenEvent`, `TokenLogprob`, `TokenMetrics`, `StreamSummary`, `AnomalyEvent`).
- `src/llm_observability/proxy/`: Zero-blocking FastAPI + `httpx` streaming proxy (`app.py`), byte-level `SSEDecoder` (`sse.py`), pooled upstream client (`upstream.py`).
- `src/llm_observability/metrics/`: Composable `TokenMetric` protocol, `MetricPipeline`, `LatencyMetric`, and `EntropyMetric`.
- `src/llm_observability/telemetry/`: `AsyncTelemetryDispatcher`, `PrometheusSink`, `RecentTraceStore`, `StructuredLogSink`, `InMemorySink`, `NoopSink`.
- `src/llm_observability/inspector/`: Cold-path `AnomalyTrigger`, `EntropySpikeTrigger`, and non-blocking `InspectionQueue`.
- `deploy/observability/`: Docker Compose stack, Prometheus scrape config, 8 alert rules, and provisioned 16-panel Grafana dashboard.
- `benchmarks/bench_hotpath.py`: Hot-path micro-benchmark enforcing `< 0.1 ms / token` p99 proxy overhead.
- `scripts/`: Parallel worktree manager (`worktree.py`), MLOps stack CLI (`observability.py`), and live entropy demo runner (`entropy_demo.py`).

---

## Development & Quality Gates

```bash
make format
make check
```

`make check` enforces `ruff format`, `ruff check`, `mypy --strict` across all packages/tests/scripts, the proxy test suite, and the `< 0.1 ms` hot-path p99 benchmark gate.

### Parallel Git Worktrees

Each linked worktree bootstraps in under a second with an isolated `.venv` (offline-first `uv sync` hardlinks), isolated mypy/ruff caches, and a deterministic collision-free `LLM_OBS_SERVER__PORT` (`8100`–`8999`) that `make obs-up` and `make obs-demo` automatically target:

```bash
make wt-new BRANCH=feature/my-change
make wt-list
make wt-port
make wt-rm TARGET=feature/my-change DELETE_BRANCH=1
make wt-clean
```
