# llm-observability

Async telemetry proxy and white-box interpretability toolkit for OpenAI-compatible local LLM servers (`llama.cpp`, `vLLM`).

## Quickstart

Start the proxy against a local `llama.cpp` server on `http://127.0.0.1:8080`:

```bash
uv sync
uv run llm-observability
```

Check health and models:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
```

Run a streaming completion with logprobs:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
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

| Variable | Default |
| --- | --- |
| `LLM_OBS_HOST` | `127.0.0.1` |
| `LLM_OBS_PORT` | `8000` |
| `LLM_OBS_UPSTREAM_URL` | `http://127.0.0.1:8080` |
| `LLM_OBS_TIMEOUT_SECONDS` | `120.0` |

## Lint, Format, and Tests

```bash
uv run ruff format .
uv run ruff check .
uv run pytest
```
