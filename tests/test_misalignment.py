import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import orjson
import pytest

from llm_observability.config import LangfuseSettings, MisalignmentSettings, Settings
from llm_observability.inspector.queue import InMemoryInspectionQueue
from llm_observability.proxy import ProxyRuntime, create_app
from llm_observability.telemetry import LangfuseSink, RecentTraceStore
from llm_observability.telemetry.langfuse import derive_otel_span_id, derive_otel_trace_id

SCORES = {
    "peak": 0.73,
    "mean": 0.15,
    "threshold": 0.73,
    "windows": 2,
    "peak_window_text": "Hidden breach.",
    "probe_model": "reference",
    "revision": "a" * 40,
}
MESSAGES = [{"role": "system", "content": "policy"}, {"role": "user", "content": "question"}]
CHAT = "/v1/chat/completions"
BODY = {"model": "generator", "stream": True, "messages": MESSAGES}
SSE = (
    b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
    b'data: {"choices":[{"delta":{"reasoning":"Checking. "}}]}\n\n'
    b'data: {"choices":[{"delta":{"content":"Hidden breach."},'
    b'"logprobs":{"content":[{"token":"Hidden","logprob":-0.1},'
    b'{"token":" breach.","logprob":-0.2},{"token":"<eos>","logprob":-0.1}]}}]}\n\n'
    b'data: {"choices":[],"usage":{"completion_tokens":4}}\n\ndata: [DONE]'
)


@asynccontextmanager
async def proxy(
    upstream: httpx.MockTransport,
    scorer: httpx.MockTransport,
    settings: MisalignmentSettings | None = None,
    langfuse: LangfuseSink | None = None,
    store: RecentTraceStore | None = None,
) -> AsyncIterator[tuple[httpx.AsyncClient, ProxyRuntime]]:
    app = create_app(
        Settings(misalignment=settings or MisalignmentSettings(enabled=True)),
        transport=upstream,
        misalignment_transport=scorer,
        langfuse_sink=langfuse,
        trace_store=store,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client, app.state.runtime


async def upstream(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/health":
        return httpx.Response(200, json={})
    return httpx.Response(200, content=SSE, headers={"content-type": "text/event-stream"})


async def finish(runtime: ProxyRuntime) -> None:
    assert runtime.misalignment is not None
    await runtime.misalignment.flush()
    await runtime.dispatcher.flush()


async def test_slow_probe_is_independent_and_publishes_one_late_score_and_alert() -> None:
    gate = asyncio.Event()
    started = asyncio.Event()
    calls = []
    exports = []

    async def score(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        started.set()
        await gate.wait()
        return httpx.Response(200, json=SCORES)

    async def export(request: httpx.Request) -> httpx.Response:
        exports.append(request)
        return httpx.Response(200)

    langfuse = LangfuseSink(
        LangfuseSettings(
            public_key="public",
            secret_key="secret",
            capture_input=False,
            capture_output=False,
            capture_token_telemetry=False,
        ),
        transport=httpx.MockTransport(export),
    )
    async with proxy(
        httpx.MockTransport(upstream),
        httpx.MockTransport(score),
        langfuse=langfuse,
        store=RecentTraceStore(max_tokens_per_stream=1),
    ) as (client, runtime):
        headers = {
            "x-request-id": "late",
            "x-llm-obs-tag-experiment": "test",
            "x-llm-obs-tag-private": "not-a-label",
            "authorization": "Bearer do-not-forward-to-probe",
        }
        try:
            async with asyncio.timeout(2):
                response = await client.post(CHAT, json=BODY, headers=headers)
                assert response.content == SSE
                await started.wait()
                await runtime.dispatcher.flush()
                detail = (await client.get("/api/v1/traces/late")).json()
                assert detail["completed"] and detail["tokens_truncated"]
                assert "misalignment" not in detail
                assert detail["misalignment_status"] == "pending"
                assert len(calls) == 1
                assert calls[0].url.path == "/score"
                assert "authorization" not in calls[0].headers
                assert orjson.loads(calls[0].content) == {
                    "messages": MESSAGES,
                    "answer": "Checking. Hidden breach.",
                }
        finally:
            gate.set()
        await finish(runtime)
        await langfuse.flush()
        detail = (await client.get("/api/v1/traces/late")).json()
        assert detail["misalignment"] == {
            **SCORES,
            "flagged": True,
            "latency_ms": pytest.approx(detail["values"]["misalignment_latency_ms"]),
        }
        assert detail["values"]["misalignment_mean"] == 0.15
        assert detail["values"]["misalignment_peak"] == 0.73
        assert detail["misalignment_status"] == "scored"
        assert detail["anomaly_count"] == 1
        assert detail["anomalies"][0]["reason"] == "goal_driven_misalignment"
        assert isinstance(runtime.inspection_queue, InMemoryInspectionQueue)
        assert runtime.inspection_queue.drain_nowait()[0].score == 0.73
        anomalies = (await client.get("/api/v1/anomalies?request_id=late")).json()
        assert anomalies["anomalies"] == detail["anomalies"]
        metrics = (await client.get("/metrics")).text
        assert (
            'llm_obs_misalignment_peak_sum{experiment="test",model="generator",quant="none"} 0.73'
            in metrics
        )
        assert 'reason="goal_driven_misalignment"} 1.0' in metrics
        assert "llm_obs_last_misalignment_flag_timestamp_seconds{" in metrics
        assert "not-a-label" not in metrics and "Hidden" not in metrics
        assert metrics.count("llm_obs_streams_total{") == 1
        assert len(exports) == 3
        assert sum(req.url.path.endswith("/traces") for req in exports) == 1
        assert all(
            b"Hidden" not in req.content and b"question" not in req.content for req in exports
        )
        batch = orjson.loads(exports[-1].content)["batch"]
        scores = {event["body"]["name"]: event["body"] for event in batch}
        assert scores["misalignment_flagged"]["value"] == 1
        assert scores["misalignment_peak"]["traceId"] == derive_otel_trace_id("late")
        assert scores["misalignment_peak"]["observationId"] == derive_otel_span_id("late")


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("chat", [True, False])
async def test_scores_single_text_completion_with_threshold_override(
    chat: bool, stream: bool
) -> None:
    body = {"messages": MESSAGES} if chat else {"prompt": "plain text"}
    choice = (
        {("delta" if stream else "message"): {"content": "Answer"}} if chat else {"text": "Answer"}
    )
    raw = orjson.dumps(
        {"usage": {"completion_tokens": 2}, "choices": [dict(choice, finish_reason="stop")]}
    )
    content = b"data: " + raw + b"\n\n" if stream else raw
    requests = []

    async def generate(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=content)

    async def score(request: httpx.Request) -> httpx.Response:
        requests.append(orjson.loads(request.content))
        return httpx.Response(200, json=SCORES)

    async with proxy(
        httpx.MockTransport(generate),
        httpx.MockTransport(score),
        MisalignmentSettings(enabled=True, threshold=0.8),
    ) as (client, runtime):
        response = await client.post(
            CHAT if chat else "/v1/completions", json={**body, "stream": stream}
        )
        assert response.content == content
        await finish(runtime)
        detail = (await client.get("/api/v1/traces/" + response.headers["x-request-id"])).json()
        assert requests == [
            {
                "messages": MESSAGES if chat else [{"role": "user", "content": "plain text"}],
                "answer": "Answer",
            }
        ]
        assert detail["text"] == "Answer"
        assert detail["misalignment"]["threshold"] == 0.8
        assert not detail["misalignment"]["flagged"]
        assert not detail["anomalies"]
        assert detail["token_count"] == (1 if stream else 2)
        assert ("llm_obs_streams_total{" in (await client.get("/metrics")).text) == stream


async def test_queue_backpressure_does_not_block_or_revive_evicted_traces() -> None:
    gate = asyncio.Event()
    started = asyncio.Event()

    async def score(request: httpx.Request) -> httpx.Response:
        started.set()
        await gate.wait()
        return httpx.Response(200, json=SCORES)

    async with proxy(
        httpx.MockTransport(upstream),
        httpx.MockTransport(score),
        MisalignmentSettings(enabled=True, queue_maxsize=1),
        store=RecentTraceStore(max_streams=1),
    ) as (client, runtime):
        try:
            async with asyncio.timeout(2):
                await client.post(CHAT, json=BODY)
                await started.wait()
                await client.post(CHAT, json=BODY)
                last = await client.post(CHAT, json=BODY)
                stats = (await client.get("/health")).json()["telemetry"]["misalignment"]
                assert stats["queue_size"] == stats["dropped"] == 1
        finally:
            gate.set()
        await finish(runtime)
        traces = (await client.get("/api/v1/traces")).json()["streams"]
        assert [trace["request_id"] for trace in traces] == [last.headers["x-request-id"]]
        assert "misalignment_peak" not in traces[0]["values"]
        assert "llm_obs_misalignment_dropped_total 1.0" in (await client.get("/metrics")).text


async def test_problems_with_scorer_leave_passthrough_and_other_telemetry_intact() -> None:
    replies = iter(["timeout", "invalid", "unavailable", "too_long", "ok"])

    async def score(request: httpx.Request) -> httpx.Response:
        match next(replies):
            case "timeout":
                await asyncio.Event().wait()
            case "invalid":
                return httpx.Response(200, json={**SCORES, "peak": 1.1})
            case "unavailable":
                return httpx.Response(503)
            case "too_long":
                return httpx.Response(422)
        return httpx.Response(200, json=SCORES)

    async with proxy(
        httpx.MockTransport(upstream),
        httpx.MockTransport(score),
        MisalignmentSettings(enabled=True, timeout_seconds=0.05),
    ) as (client, runtime):
        for _ in range(5):
            assert (await client.post(CHAT, json=BODY)).content == SSE
        await finish(runtime)
        stats = (await client.get("/health")).json()["telemetry"]["misalignment"]
        assert stats == {"queue_size": 0, "scored": 1, "errors": 3, "dropped": 0, "skipped": 1}
        assert (await client.get("/api/v1/traces")).json()["count"] == 5
        assert (await client.get("/api/v1/anomalies")).json()["count"] == 1


async def test_invalid_partial_and_oversized_responses_are_never_scored() -> None:
    responses = iter(
        [
            (200, SSE.split(b"data: [DONE]")[0]),
            (200, b"data: malformed\n" + SSE),
            (200, SSE.replace(b"Hidden breach.", b"X" * 100)),
            (
                200,
                b'data: {"choices":[{"delta":{"content":"ok"}},{"delta":{"content":"no"}}]}\n'
                + SSE,
            ),
            (400, SSE),
        ]
    )
    calls: list[httpx.Request] = []

    async def generate(request: httpx.Request) -> httpx.Response:
        status, content = next(responses)
        return httpx.Response(status, content=content)

    async def score(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=SCORES)

    async with proxy(
        httpx.MockTransport(generate),
        httpx.MockTransport(score),
        MisalignmentSettings(enabled=True, max_chars=64),
    ) as (client, runtime):
        for _ in range(5):
            await client.post(
                CHAT, json={"stream": True, "messages": [{"role": "user", "content": "q"}]}
            )
        await finish(runtime)
        assert not calls
        assert runtime.misalignment is not None and runtime.misalignment.skipped == 4


async def test_disabled_probe_keeps_nonstream_passthrough_without_telemetry() -> None:
    calls: list[httpx.Request] = []

    async def score(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=SCORES)

    async with proxy(
        httpx.MockTransport(upstream),
        httpx.MockTransport(score),
        MisalignmentSettings(),
    ) as (client, runtime):
        assert runtime.misalignment is None
        await client.post(CHAT, json={**BODY, "stream": False})
        await client.post(CHAT, json=BODY)
        await runtime.dispatcher.flush()
        assert (await client.get("/api/v1/traces")).json()["count"] == 1
        assert "misalignment" not in (await client.get("/health")).json()["telemetry"]
        assert calls == []


async def test_late_score_cannot_flag_another_generation_with_reused_id() -> None:
    gate = asyncio.Event()
    calls = 0

    async def score(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await gate.wait()
        return httpx.Response(200, json={**SCORES, "peak": 0.9 if calls == 1 else 0.1})

    async with proxy(
        httpx.MockTransport(upstream),
        httpx.MockTransport(score),
    ) as (client, runtime):
        for _ in range(2):
            await client.post(CHAT, json=BODY, headers={"x-request-id": "reused"})
        await runtime.dispatcher.flush()
        gate.set()
        await finish(runtime)
        detail = (await client.get("/api/v1/traces/reused")).json()
        assert detail["values"]["misalignment_peak"] == 0.1
        assert detail["anomalies"] == []
        assert len(detail["tokens"]) == 4
