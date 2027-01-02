import json
import math
from pathlib import Path

import httpx
import orjson
import pytest

from llm_observability.config import (
    ObservabilitySettings,
    Settings,
    TelemetrySettings,
    UpstreamSettings,
)
from llm_observability.domain.events import AnomalyEvent, StreamSummary, TokenMetrics
from llm_observability.proxy import ProxyRuntime, create_app
from llm_observability.telemetry import PrometheusSink, RecentTraceStore
from scripts.observability import write_scrape_targets

ROOT = Path(__file__).resolve().parent.parent


async def test_prometheus_sink_records_metrics_and_bounds_tag_cardinality() -> None:
    sink = PrometheusSink(tag_labels=("quant", "experiment"))
    await sink.emit_token(
        TokenMetrics(
            request_id="req-1",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=0,
            token="Paris",
            timestamp_ns=1_000_000_000,
            proxy_overhead_ns=25_000,
            values={"entropy": 0.05, "surprisal": 0.02, "top_k_mass": 0.99, "tpot_ms": 12.0},
            tags={
                "quant": "Q4_K_M",
                "experiment": "factual_recall",
                "unbounded_user": "user-999999",
            },
        )
    )
    await sink.emit_summary(
        StreamSummary(
            request_id="req-1",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            endpoint="/v1/chat/completions",
            token_count=1,
            duration_ms=42.0,
            ttft_ms=15.0,
            mean_tpot_ms=12.0,
            mean_proxy_overhead_ms=0.025,
            values={
                "mean_entropy": 0.05,
                "max_entropy": 0.05,
                "perplexity": 1.02,
                "tokens_per_second": 24.0,
            },
            tags={"quant": "Q4_K_M", "experiment": "factual_recall"},
        )
    )
    await sink.emit_anomaly(
        AnomalyEvent(
            request_id="req-1",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            reason="entropy_spike",
            score=1.42,
            token_index=0,
            timestamp_ns=1_000_000_000,
            payload={"tags": {"quant": "Q4_K_M"}},
        )
    )
    sink.update_runtime_stats(
        telemetry_queue_size=3,
        telemetry_dropped=0,
        inspection_queue_size=1,
        inspection_dropped=0,
    )

    body_bytes, content_type = sink.render()
    text = body_bytes.decode("utf-8")

    expected_tokens = (
        'llm_obs_tokens_total{experiment="factual_recall",'
        'model="Qwen3.5-4B-Q4_K_M.gguf",quant="Q4_K_M"} 1.0'
    )
    expected_last_mean = (
        'llm_obs_last_stream_mean_entropy_nats{experiment="factual_recall",'
        'model="Qwen3.5-4B-Q4_K_M.gguf",quant="Q4_K_M"} 0.05'
    )
    expected_anomaly = (
        'llm_obs_anomalies_total{experiment="none",'
        'model="Qwen3.5-4B-Q4_K_M.gguf",quant="Q4_K_M",reason="entropy_spike"} 1.0'
    )

    assert "text/plain" in content_type
    assert expected_tokens in text
    assert 'llm_obs_token_entropy_nats_count{experiment="factual_recall"' in text
    assert 'llm_obs_stream_perplexity_count{endpoint="/v1/chat/completions"' in text
    assert expected_last_mean in text
    assert expected_anomaly in text
    assert "llm_obs_telemetry_queue_size 3.0" in text
    assert "unbounded_user" not in text
    assert "user-999999" not in text


async def test_recent_trace_store_enforces_bounds_and_filters() -> None:
    store = RecentTraceStore(max_streams=2, max_tokens_per_stream=2, max_anomalies=2)
    for req_idx in range(3):
        req_id = f"req-{req_idx}"
        for tok_idx in range(3):
            await store.emit_token(
                TokenMetrics(
                    request_id=req_id,
                    model="model-a" if req_idx < 2 else "model-b",
                    token_index=tok_idx,
                    token=f"t{tok_idx}",
                    timestamp_ns=tok_idx,
                    proxy_overhead_ns=10_000,
                    values={"entropy": 0.2 * tok_idx},
                    tags={"experiment": f"exp-{req_idx}"},
                )
            )
        await store.emit_summary(
            StreamSummary(
                request_id=req_id,
                model="model-a" if req_idx < 2 else "model-b",
                endpoint="/v1/chat/completions",
                token_count=3,
                duration_ms=20.0,
                ttft_ms=5.0,
                mean_tpot_ms=7.5,
                mean_proxy_overhead_ms=0.01,
                values={"mean_entropy": 0.2},
                tags={"experiment": f"exp-{req_idx}"},
            )
        )
        await store.emit_anomaly(
            AnomalyEvent(
                request_id=req_id,
                model="model-a" if req_idx < 2 else "model-b",
                reason="entropy_spike",
                score=1.2 + req_idx,
                token_index=2,
                timestamp_ns=2,
                payload={"tags": {"experiment": f"exp-{req_idx}"}},
            )
        )

    all_streams = store.list_streams()
    assert [s["request_id"] for s in all_streams] == ["req-2", "req-1"]
    assert store.get_stream("req-0") is None

    filtered = store.list_streams(model="model-b", experiment="exp-2")
    assert len(filtered) == 1
    assert filtered[0]["request_id"] == "req-2"

    detail = store.get_stream("req-2")
    assert detail is not None
    assert detail["tokens_truncated"] is True
    assert len(detail["tokens"]) == 2
    assert detail["text"] == "t0t1"
    assert len(detail["anomalies"]) == 1

    anomalies = store.list_anomalies()
    assert [a["request_id"] for a in anomalies] == ["req-2", "req-1"]


async def test_proxy_exposes_metrics_traces_and_anomalies_end_to_end() -> None:
    confident_chunk = orjson.dumps(
        {
            "id": "1",
            "model": "Qwen3.5-4B-Q4_K_M.gguf",
            "choices": [
                {
                    "delta": {"content": "Paris"},
                    "logprobs": {
                        "content": [
                            {
                                "id": 100,
                                "token": "Paris",
                                "logprob": -0.01,
                                "top_logprobs": [
                                    {"id": 100, "token": "Paris", "logprob": -0.01},
                                    {"id": 101, "token": "Lyon", "logprob": -5.0},
                                ],
                            }
                        ]
                    },
                }
            ],
        }
    )
    uniform_lp = math.log(0.25)
    uncertain_chunk = orjson.dumps(
        {
            "id": "2",
            "model": "Qwen3.5-4B-Q4_K_M.gguf",
            "choices": [
                {
                    "delta": {"content": " maybe"},
                    "logprobs": {
                        "content": [
                            {
                                "id": 200,
                                "token": " maybe",
                                "logprob": uniform_lp,
                                "top_logprobs": [
                                    {"id": 200, "token": " maybe", "logprob": uniform_lp},
                                    {"id": 201, "token": " perhaps", "logprob": uniform_lp},
                                    {"id": 202, "token": " likely", "logprob": uniform_lp},
                                    {"id": 203, "token": " possibly", "logprob": uniform_lp},
                                ],
                            }
                        ]
                    },
                }
            ],
        }
    )
    sse = b"data: " + confident_chunk + b"\n\ndata: " + uncertain_chunk + b"\n\ndata: [DONE]\n\n"

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    settings = Settings(
        upstream=UpstreamSettings(base_url="http://upstream.test"),
        telemetry=TelemetrySettings(entropy_spike_threshold=1.0),
    )
    app = create_app(settings=settings, transport=httpx.MockTransport(handler))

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
                "X-Request-ID": "req-e2e-obs",
                "X-LLM-Obs-Tag-Quant": "Q4_K_M",
                "X-LLM-Obs-Tag-Experiment": "mixed_probe",
            },
            json={
                "model": "Qwen3.5-4B-Q4_K_M.gguf",
                "messages": [{"role": "user", "content": "test"}],
                "stream": True,
                "logprobs": True,
                "top_logprobs": 4,
            },
        ) as resp:
            assert resp.status_code == 200
            await resp.aread()

        runtime: ProxyRuntime = app.state.runtime
        await runtime.dispatcher.flush()

        metrics_resp = await client.get("/metrics")
        traces_resp = await client.get("/api/v1/traces", params={"experiment": "mixed_probe"})
        detail_resp = await client.get("/api/v1/traces/req-e2e-obs")
        missing_resp = await client.get("/api/v1/traces/does-not-exist")
        anomalies_resp = await client.get("/api/v1/anomalies", params={"request_id": "req-e2e-obs"})

    expected_e2e_tokens = (
        'llm_obs_tokens_total{experiment="mixed_probe",'
        'model="Qwen3.5-4B-Q4_K_M.gguf",quant="Q4_K_M"} 2.0'
    )
    expected_e2e_anomaly = (
        'llm_obs_anomalies_total{experiment="mixed_probe",'
        'model="Qwen3.5-4B-Q4_K_M.gguf",quant="Q4_K_M",reason="entropy_spike"} 1.0'
    )
    assert metrics_resp.status_code == 200
    assert expected_e2e_tokens in metrics_resp.text
    assert expected_e2e_anomaly in metrics_resp.text

    assert traces_resp.status_code == 200
    traces_body = traces_resp.json()
    assert traces_body["count"] == 1
    assert traces_body["streams"][0]["request_id"] == "req-e2e-obs"
    assert traces_body["streams"][0]["anomaly_count"] == 1

    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["text"] == "Paris maybe"
    assert len(detail["tokens"]) == 2
    assert detail["tokens"][0]["values"]["entropy"] < 0.2
    assert detail["tokens"][1]["values"]["entropy"] == pytest.approx(math.log(4.0))
    assert len(detail["anomalies"]) == 1

    assert missing_resp.status_code == 404

    assert anomalies_resp.status_code == 200
    anomalies_body = anomalies_resp.json()
    assert anomalies_body["count"] == 1
    assert anomalies_body["anomalies"][0]["reason"] == "entropy_spike"


async def test_observability_endpoints_return_404_when_disabled() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok"})

    settings = Settings(
        upstream=UpstreamSettings(base_url="http://upstream.test"),
        observability=ObservabilitySettings(
            prometheus_enabled=False,
            trace_store_enabled=False,
        ),
    )
    app = create_app(settings=settings, transport=httpx.MockTransport(handler))

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        assert (await client.get("/metrics")).status_code == 404
        assert (await client.get("/api/v1/traces")).status_code == 404
        assert (await client.get("/api/v1/traces/req-1")).status_code == 404
        assert (await client.get("/api/v1/anomalies")).status_code == 404


def test_provisioned_grafana_dashboard_and_targets(tmp_path: Path) -> None:
    dashboard_path = (
        ROOT / "deploy" / "observability" / "grafana" / "dashboards" / "llm-observability.json"
    )
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))
    assert dashboard["uid"] == "llm-observability-overview"
    variable_names = [v["name"] for v in dashboard["templating"]["list"]]
    assert variable_names == ["model", "quant", "experiment"]
    assert len(dashboard["panels"]) >= 12
    for panel in dashboard["panels"]:
        assert panel["datasource"]["uid"] == "llm-obs-prometheus"
        assert panel["targets"]
        for target in panel["targets"]:
            assert "llm_obs_" in target["expr"] or "up{" in target["expr"]

    alerts_path = ROOT / "deploy" / "observability" / "prometheus" / "alerts.yml"
    alerts_text = alerts_path.read_text(encoding="utf-8")
    assert "LLMHighTokenEntropyP95" in alerts_text
    assert "LLMProxyOverheadSLOBreach" in alerts_text
    assert "LLMGoalDrivenMisalignment" in alerts_text
    assert "LLMMisalignmentScoringFailures" in alerts_text
    assert "llm_obs_last_misalignment_peak" in json.dumps(dashboard["panels"])
    assert "llm_obs_last_misalignment_mean" in json.dumps(dashboard["panels"])
    assert "llm_obs_misalignment_latency_seconds_bucket" in json.dumps(dashboard["panels"])

    targets_dir = write_scrape_targets(tmp_path, proxy_port=8734)
    written = json.loads((targets_dir / "proxy.json").read_text(encoding="utf-8"))
    assert written[0]["targets"] == ["host.docker.internal:8734"]
