import asyncio
import time
from collections.abc import AsyncIterator

import httpx
import orjson

from llm_observability.config import MisalignmentSettings, Settings, UpstreamSettings
from llm_observability.proxy import ProxyRuntime, create_app
from llm_observability.telemetry.sinks import InMemorySink

WARMUP_STREAMS = 1
STREAMS = 10
TOKENS_PER_STREAM = 500
TARGET_P99_MS = 0.1


def _build_chunks(count: int) -> tuple[bytes, ...]:
    chunks: list[bytes] = []
    for idx in range(count):
        payload = orjson.dumps(
            {
                "id": f"chatcmpl-{idx}",
                "model": "Qwen3.5-4B-Q4_K_M.gguf",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": None,
                        "delta": {"content": f"tok{idx}"},
                        "logprobs": {
                            "content": [
                                {
                                    "id": 1000 + idx,
                                    "token": f"tok{idx}",
                                    "logprob": -0.15,
                                    "top_logprobs": [
                                        {"id": 1000 + idx, "token": f"tok{idx}", "logprob": -0.15},
                                        {"id": 2000 + idx, "token": "alt1", "logprob": -2.1},
                                        {"id": 3000 + idx, "token": "alt2", "logprob": -3.4},
                                        {"id": 4000 + idx, "token": "alt3", "logprob": -4.2},
                                        {"id": 5000 + idx, "token": "alt4", "logprob": -5.0},
                                    ],
                                }
                            ]
                        },
                    }
                ],
            }
        )
        chunks.append(b"data: " + payload + b"\n\n")
    chunks.append(b"data: [DONE]\n\n")
    return tuple(chunks)


class ChunkedByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


def _percentile(sorted_values: list[float], pct: float) -> float:
    index = min(len(sorted_values) - 1, int(len(sorted_values) * pct))
    return sorted_values[index]


async def _run_stream(client: httpx.AsyncClient, body: bytes) -> None:
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        content=body,
        headers={"content-type": "application/json"},
    ) as resp:
        async for _ in resp.aiter_bytes():
            pass


async def run_benchmark(*, misalignment: bool = False) -> None:
    chunks = _build_chunks(TOKENS_PER_STREAM)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=ChunkedByteStream(chunks),
            headers={"content-type": "text/event-stream"},
        )

    release_probe = asyncio.Event()

    async def score(request: httpx.Request) -> httpx.Response:
        await release_probe.wait()
        return httpx.Response(
            200,
            json={
                "peak": 0.1,
                "mean": 0.1,
                "threshold": 0.5,
                "windows": 1,
                "peak_window_text": "tok0",
                "probe_model": "bench",
                "revision": "a" * 40,
            },
        )

    sink = InMemorySink()
    settings = Settings(
        upstream=UpstreamSettings(base_url="http://bench.local"),
        misalignment=MisalignmentSettings(enabled=misalignment),
    )
    app = create_app(
        settings=settings,
        transport=httpx.MockTransport(handler),
        sinks=(sink,),
        misalignment_transport=httpx.MockTransport(score),
    )
    body = orjson.dumps(
        {
            "model": "Qwen3.5-4B-Q4_K_M.gguf",
            "messages": [{"role": "user", "content": "benchmark"}],
            "stream": True,
            "logprobs": True,
            "top_logprobs": 5,
        }
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://bench",
        ) as client,
    ):
        runtime: ProxyRuntime = app.state.runtime
        for _ in range(WARMUP_STREAMS):
            await _run_stream(client, body)
        await runtime.dispatcher.flush()
        sink.token_metrics.clear()
        sink.summaries.clear()

        started = time.perf_counter()
        for _ in range(STREAMS):
            await _run_stream(client, body)
        await runtime.dispatcher.flush()
        elapsed = time.perf_counter() - started
        release_probe.set()
        if runtime.misalignment is not None:
            await runtime.misalignment.flush()
            await runtime.dispatcher.flush()
            if len(sink.misalignment_results) != WARMUP_STREAMS + STREAMS:
                raise SystemExit("Probe did not score every response")
        if (
            runtime.dispatcher.dropped_count
            or len(sink.token_metrics) != STREAMS * TOKENS_PER_STREAM
        ):
            raise SystemExit("Dropped telemetry while benchmarking")

    overheads_ms = sorted(m.proxy_overhead_ns / 1_000_000.0 for m in sink.token_metrics)
    total_tokens = len(overheads_ms)
    mean_ms = sum(overheads_ms) / total_tokens
    p50_ms = _percentile(overheads_ms, 0.50)
    p95_ms = _percentile(overheads_ms, 0.95)
    p99_ms = _percentile(overheads_ms, 0.99)
    max_ms = overheads_ms[-1]
    throughput = total_tokens / elapsed

    print(
        f"misalignment={misalignment} tokens={total_tokens} elapsed={elapsed:.3f}s "
        f"throughput={throughput:,.0f} tok/s "
        f"overhead_ms(mean={mean_ms:.4f}, p50={p50_ms:.4f}, p95={p95_ms:.4f}, "
        f"p99={p99_ms:.4f}, max={max_ms:.4f})"
    )
    if p99_ms >= TARGET_P99_MS:
        raise SystemExit(
            f"Proxy p99 overhead {p99_ms:.4f} ms exceeded target {TARGET_P99_MS:.2f} ms"
        )


def main() -> None:
    asyncio.run(run_benchmark())
    asyncio.run(run_benchmark(misalignment=True))


if __name__ == "__main__":
    main()
