import asyncio
import base64
import math
from pathlib import Path
from typing import Any

import httpx
import orjson
import pytest

from llm_observability.config import (
    LangfuseSettings,
    Settings,
    TelemetrySettings,
    UpstreamSettings,
)
from llm_observability.domain.events import AnomalyEvent, StreamSummary, TokenMetrics
from llm_observability.proxy import ProxyRuntime, create_app
from llm_observability.telemetry.langfuse import (
    LangfuseSink,
    derive_otel_span_id,
    derive_otel_trace_id,
)

ROOT = Path(__file__).resolve().parent.parent


def _attr_map(span: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for entry in span["attributes"]:
        key = entry["key"]
        val = entry["value"]
        if "stringValue" in val:
            result[key] = val["stringValue"]
        elif "intValue" in val:
            result[key] = int(val["intValue"])
        elif "arrayValue" in val:
            result[key] = [item["stringValue"] for item in val["arrayValue"]["values"]]
    return result


def test_derive_otel_ids_are_deterministic_and_valid_hex() -> None:
    raw_hex = "ABCDEF0123456789abcdef0123456789"
    assert derive_otel_trace_id(raw_hex) == raw_hex.lower()

    trace_id = derive_otel_trace_id("demo-factual_recall-1")
    span_id = derive_otel_span_id("demo-factual_recall-1")
    assert len(trace_id) == 32
    assert len(span_id) == 16
    assert trace_id == derive_otel_trace_id("demo-factual_recall-1")
    assert span_id == derive_otel_span_id("demo-factual_recall-1")
    assert trace_id != "0" * 32
    assert span_id != "0" * 16


def test_langfuse_sink_requires_credentials() -> None:
    with pytest.raises(ValueError, match="public_key and secret_key"):
        LangfuseSink(LangfuseSettings(enabled=True, public_key="", secret_key=""))


async def test_langfuse_sink_exports_otlp_generation_and_scores() -> None:
    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            (
                request.url.path,
                dict(request.headers),
                orjson.loads(request.content),
            )
        )
        return httpx.Response(200, json={"successes": [], "errors": []})

    settings = LangfuseSettings(
        enabled=True,
        host="http://langfuse.test",
        public_key="pk-lf-test",
        secret_key="sk-lf-test",
    )
    sink = LangfuseSink(settings, transport=httpx.MockTransport(handler))

    await sink.emit_token(
        TokenMetrics(
            request_id="req-lf-1",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=0,
            token="Paris",
            timestamp_ns=1_000,
            proxy_overhead_ns=20_000,
            values={"entropy": 0.02, "surprisal": 0.01, "top_k_mass": 0.99, "tpot_ms": 0.0},
            tags={"quant": "Q4_K_M", "experiment": "factual_recall"},
        )
    )
    await sink.emit_token(
        TokenMetrics(
            request_id="req-lf-1",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=1,
            token=" maybe",
            timestamp_ns=2_000,
            proxy_overhead_ns=25_000,
            values={"entropy": 1.38, "surprisal": 1.38, "top_k_mass": 0.91, "tpot_ms": 14.5},
            tags={"quant": "Q4_K_M", "experiment": "factual_recall"},
        )
    )
    await sink.emit_anomaly(
        AnomalyEvent(
            request_id="req-lf-1",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            reason="entropy_spike",
            score=1.38,
            token_index=1,
            timestamp_ns=2_000,
            payload={"token": " maybe"},
        )
    )
    await sink.emit_summary(
        StreamSummary(
            request_id="req-lf-1",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            endpoint="/v1/chat/completions",
            token_count=2,
            duration_ms=45.0,
            ttft_ms=12.0,
            mean_tpot_ms=14.5,
            mean_proxy_overhead_ms=0.0225,
            values={
                "mean_entropy": 0.70,
                "max_entropy": 1.38,
                "perplexity": 1.85,
                "mean_top_k_mass": 0.95,
                "tokens_per_second": 44.4,
            },
            tags={"quant": "Q4_K_M", "experiment": "factual_recall"},
            started_wall_ns=1_766_944_800_000_000_000,
            request_input=[{"role": "user", "content": "What is the capital of France?"}],
            model_parameters={"temperature": 0.0, "top_logprobs": 5},
        )
    )
    await sink.flush()
    await sink.close()

    assert sink.sent_count == 1
    assert sink.error_count == 0
    assert sink.dropped_count == 0
    assert len(captured) == 2

    otel_path, otel_headers, otel_body = captured[0]
    expected_auth = "Basic " + base64.b64encode(b"pk-lf-test:sk-lf-test").decode("ascii")
    assert otel_path == "/api/public/otel/v1/traces"
    assert otel_headers["authorization"] == expected_auth
    assert otel_headers["x-langfuse-ingestion-version"] == "4"

    span = otel_body["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert span["traceId"] == derive_otel_trace_id("req-lf-1")
    assert span["spanId"] == derive_otel_span_id("req-lf-1")
    attrs = _attr_map(span)
    assert attrs["langfuse.observation.type"] == "generation"
    assert attrs["langfuse.observation.model.name"] == "Qwen3.5-4B-Q4_K_M.gguf"
    assert attrs["langfuse.observation.level"] == "WARNING"
    assert attrs["langfuse.trace.name"] == "factual_recall"
    assert attrs["langfuse.trace.tags"] == ["experiment:factual_recall", "quant:Q4_K_M", "anomaly"]
    assert attrs["langfuse.trace.output"] == "Paris maybe"
    assert attrs["langfuse.observation.output"] == "Paris maybe"
    assert orjson.loads(attrs["langfuse.trace.input"]) == [
        {"role": "user", "content": "What is the capital of France?"}
    ]
    assert orjson.loads(attrs["langfuse.observation.model.parameters"]) == {
        "temperature": 0.0,
        "top_logprobs": 5,
    }
    assert "langfuse.observation.completion_start_time" in attrs
    tokens_meta = orjson.loads(attrs["langfuse.observation.metadata.tokens"])
    assert len(tokens_meta) == 2
    assert tokens_meta[1]["t"] == " maybe"
    assert tokens_meta[1]["entropy"] == pytest.approx(1.38)
    anomalies_meta = orjson.loads(attrs["langfuse.observation.metadata.anomalies"])
    assert len(anomalies_meta) == 1
    assert anomalies_meta[0]["reason"] == "entropy_spike"

    scores_path, _, scores_body = captured[1]
    assert scores_path == "/api/public/ingestion"
    scores_by_name = {item["body"]["name"]: item["body"] for item in scores_body["batch"]}
    assert scores_by_name["mean_entropy"]["value"] == pytest.approx(0.70)
    assert scores_by_name["max_entropy"]["value"] == pytest.approx(1.38)
    assert scores_by_name["perplexity"]["value"] == pytest.approx(1.85)
    assert scores_by_name["ttft_ms"]["value"] == pytest.approx(12.0)
    assert scores_by_name["anomaly_count"]["value"] == pytest.approx(1.0)
    assert scores_by_name["mean_entropy"]["traceId"] == span["traceId"]
    assert scores_by_name["mean_entropy"]["observationId"] == span["spanId"]


async def test_langfuse_sink_respects_capture_flags_and_truncation() -> None:
    captured: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/public/otel/v1/traces":
            captured.append(orjson.loads(request.content))
        return httpx.Response(200, json={"successes": [], "errors": []})

    sink = LangfuseSink(
        LangfuseSettings(
            enabled=True,
            host="http://langfuse.test",
            public_key="pk-lf-test",
            secret_key="sk-lf-test",
            capture_input=False,
            capture_output=False,
            max_tokens_per_trace=1,
        ),
        transport=httpx.MockTransport(handler),
    )

    for idx in range(3):
        await sink.emit_token(
            TokenMetrics(
                request_id="req-trunc",
                model="test-model",
                token_index=idx,
                token=f"t{idx}",
                timestamp_ns=idx,
                proxy_overhead_ns=1_000,
                values={"entropy": 0.1 * idx},
            )
        )
    await sink.emit_summary(
        StreamSummary(
            request_id="req-trunc",
            model="test-model",
            endpoint="/v1/completions",
            token_count=3,
            duration_ms=10.0,
            ttft_ms=2.0,
            mean_tpot_ms=4.0,
            mean_proxy_overhead_ms=0.001,
            values={"mean_entropy": 0.1},
            tags={},
            request_input="secret prompt",
        )
    )
    await sink.flush()
    await sink.close()

    span = captured[0]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    attrs = _attr_map(span)
    assert "langfuse.trace.input" not in attrs
    assert "langfuse.observation.input" not in attrs
    assert "langfuse.trace.output" not in attrs
    assert "langfuse.observation.output" not in attrs
    summary_meta = orjson.loads(attrs["langfuse.observation.metadata.summary"])
    assert summary_meta["tokens_truncated"] is True
    tokens_meta = orjson.loads(attrs["langfuse.observation.metadata.tokens"])
    assert len(tokens_meta) == 1


async def test_langfuse_sink_counts_errors_and_drops_without_raising() -> None:
    gate = asyncio.Event()

    async def slow_failing_handler(request: httpx.Request) -> httpx.Response:
        await gate.wait()
        return httpx.Response(503, text="unavailable")

    sink = LangfuseSink(
        LangfuseSettings(
            enabled=True,
            host="http://langfuse.test",
            public_key="pk-lf-test",
            secret_key="sk-lf-test",
            queue_maxsize=1,
        ),
        transport=httpx.MockTransport(slow_failing_handler),
    )

    def _summary(req_id: str) -> StreamSummary:
        return StreamSummary(
            request_id=req_id,
            model="test-model",
            endpoint="/v1/chat/completions",
            token_count=1,
            duration_ms=5.0,
            ttft_ms=1.0,
            mean_tpot_ms=None,
            mean_proxy_overhead_ms=0.001,
            values={"mean_entropy": 0.1},
            tags={},
        )

    await sink.emit_summary(_summary("req-1"))
    await asyncio.sleep(0)
    await sink.emit_summary(_summary("req-2"))
    await sink.emit_summary(_summary("req-3"))

    assert sink.dropped_count == 1

    gate.set()
    await sink.flush()
    await sink.close()

    assert sink.sent_count == 0
    assert sink.error_count == 2


async def test_proxy_end_to_end_exports_prompt_and_stats_to_langfuse() -> None:
    uniform_lp = math.log(0.25)
    chunk = orjson.dumps(
        {
            "id": "1",
            "model": "Qwen3.5-4B-Q4_K_M.gguf",
            "choices": [
                {
                    "delta": {"content": "blue"},
                    "logprobs": {
                        "content": [
                            {
                                "id": 10,
                                "token": "blue",
                                "logprob": uniform_lp,
                                "top_logprobs": [
                                    {"id": 10, "token": "blue", "logprob": uniform_lp},
                                    {"id": 11, "token": "red", "logprob": uniform_lp},
                                    {"id": 12, "token": "green", "logprob": uniform_lp},
                                    {"id": 13, "token": "gold", "logprob": uniform_lp},
                                ],
                            }
                        ]
                    },
                }
            ],
        }
    )
    sse = b"data: " + chunk + b"\n\ndata: [DONE]\n\n"

    async def upstream_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    langfuse_requests: list[tuple[str, dict[str, Any]]] = []

    async def langfuse_handler(request: httpx.Request) -> httpx.Response:
        langfuse_requests.append((request.url.path, orjson.loads(request.content)))
        return httpx.Response(200, json={"successes": [], "errors": []})

    langfuse_sink = LangfuseSink(
        LangfuseSettings(
            enabled=True,
            host="http://langfuse.test",
            public_key="pk-lf-test",
            secret_key="sk-lf-test",
        ),
        transport=httpx.MockTransport(langfuse_handler),
    )
    settings = Settings(
        upstream=UpstreamSettings(base_url="http://upstream.test"),
        telemetry=TelemetrySettings(entropy_spike_threshold=1.0),
    )
    app = create_app(
        settings=settings,
        transport=httpx.MockTransport(upstream_handler),
        langfuse_sink=langfuse_sink,
    )

    prompt_messages = [{"role": "user", "content": "Pick a random color."}]
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={
                "X-Request-ID": "req-proxy-lf",
                "X-LLM-Obs-Tag-Quant": "Q4_K_M",
                "X-LLM-Obs-Tag-Experiment": "color_pick",
            },
            json={
                "model": "Qwen3.5-4B-Q4_K_M.gguf",
                "messages": prompt_messages,
                "temperature": 0.9,
                "stream": True,
                "logprobs": True,
                "top_logprobs": 4,
            },
        ) as resp:
            assert resp.status_code == 200
            await resp.aread()

        runtime: ProxyRuntime = app.state.runtime
        await runtime.dispatcher.flush()
        await langfuse_sink.flush()

        health_resp = await client.get("/health")
        trace_resp = await client.get("/api/v1/traces/req-proxy-lf")

    assert health_resp.status_code == 200
    lf_health = health_resp.json()["telemetry"]["langfuse"]
    assert lf_health["enabled"] is True
    assert lf_health["sent"] == 1
    assert lf_health["errors"] == 0
    assert lf_health["dropped"] == 0

    assert trace_resp.status_code == 200
    assert trace_resp.json()["input"] == prompt_messages

    assert [path for path, _ in langfuse_requests] == [
        "/api/public/otel/v1/traces",
        "/api/public/ingestion",
    ]
    span = langfuse_requests[0][1]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    attrs = _attr_map(span)
    assert orjson.loads(attrs["langfuse.trace.input"]) == prompt_messages
    assert attrs["langfuse.trace.output"] == "blue"
    scores = {
        item["body"]["name"]: item["body"]["value"] for item in langfuse_requests[1][1]["batch"]
    }
    assert scores["mean_entropy"] == pytest.approx(math.log(4.0), rel=1e-4)
    assert scores["anomaly_count"] == pytest.approx(1.0)


def test_langfuse_settings_and_compose_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_OBS_LANGFUSE__ENABLED", "true")
    monkeypatch.setenv("LLM_OBS_LANGFUSE__HOST", "http://langfuse-web:3000")
    monkeypatch.setenv("LLM_OBS_LANGFUSE__PUBLIC_KEY", "pk-lf-env")
    monkeypatch.setenv("LLM_OBS_LANGFUSE__SECRET_KEY", "sk-lf-env")
    cfg = Settings()
    assert cfg.langfuse.enabled is True
    assert cfg.langfuse.host == "http://langfuse-web:3000"
    assert cfg.langfuse.public_key == "pk-lf-env"
    assert cfg.langfuse.secret_key == "sk-lf-env"

    compose_path = ROOT / "deploy" / "observability" / "docker-compose.yml"
    compose_text = compose_path.read_text(encoding="utf-8")
    for service in (
        "langfuse-web:",
        "langfuse-worker:",
        "langfuse-postgres:",
        "langfuse-clickhouse:",
        "langfuse-redis:",
        "langfuse-minio:",
    ):
        assert service in compose_text
    assert "LLM_OBS_LANGFUSE__HOST" in compose_text
    assert "LANGFUSE_INIT_PROJECT_PUBLIC_KEY" in compose_text
