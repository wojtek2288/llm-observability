import math

import httpx
import orjson
import pytest

from llm_observability.config import Settings, TelemetrySettings, UpstreamSettings
from llm_observability.domain.events import AnomalyEvent, StreamContext, TokenMetrics
from llm_observability.inspector.queue import InMemoryInspectionQueue
from llm_observability.proxy import ProxyRuntime, create_app
from llm_observability.telemetry.sinks import InMemorySink


class AlwaysTrigger:
    name = "always"

    def evaluate(
        self,
        metrics: TokenMetrics,
        context: StreamContext,
    ) -> AnomalyEvent | None:
        if metrics.token_index == 0:
            return AnomalyEvent(
                request_id=metrics.request_id,
                model=metrics.model,
                reason="test_trigger",
                score=1.0,
                token_index=metrics.token_index,
                timestamp_ns=metrics.timestamp_ns,
            )
        return None


@pytest.fixture
def mock_transport() -> httpx.MockTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "Qwen3.5-4B-Q4_K_M.gguf"}]},
            )
        if request.url.path == "/v1/chat/completions":
            payload = orjson.loads(request.content)
            if payload.get("stream"):
                chunk = orjson.dumps(
                    {
                        "id": "1",
                        "model": "Qwen3.5-4B-Q4_K_M.gguf",
                        "choices": [
                            {
                                "delta": {"content": "hello"},
                                "logprobs": {
                                    "content": [
                                        {
                                            "id": 9419,
                                            "token": "hello",
                                            "logprob": -0.1,
                                            "top_logprobs": [
                                                {"id": 9419, "token": "hello", "logprob": -0.1}
                                            ],
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                )
                sse = b"data: " + chunk + b"\n\ndata: [DONE]\n\n"
                return httpx.Response(
                    200,
                    content=sse,
                    headers={"content-type": "text/event-stream"},
                )
            return httpx.Response(
                200,
                json={
                    "id": "1",
                    "choices": [{"message": {"role": "assistant", "content": "hello"}}],
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


def _settings() -> Settings:
    return Settings(upstream=UpstreamSettings(base_url="http://upstream.test"))


async def test_health(mock_transport: httpx.MockTransport) -> None:
    app = create_app(_settings(), transport=mock_transport)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["telemetry"]["dropped"] == 0


async def test_list_models(mock_transport: httpx.MockTransport) -> None:
    app = create_app(_settings(), transport=mock_transport)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        resp = await client.get("/v1/models")
    assert resp.status_code == 200
    assert resp.json()["data"][0]["id"] == "Qwen3.5-4B-Q4_K_M.gguf"


async def test_chat_completions_non_streaming(mock_transport: httpx.MockTransport) -> None:
    app = create_app(_settings(), transport=mock_transport)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        resp = await client.post(
            "/v1/chat/completions",
            headers={"X-Request-ID": "req-nonstream"},
            json={
                "model": "Qwen3.5-4B-Q4_K_M.gguf",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    assert resp.status_code == 200
    assert resp.headers["x-request-id"] == "req-nonstream"
    assert resp.json()["choices"][0]["message"]["content"] == "hello"


async def test_chat_completions_streaming_emits_metrics_and_anomalies(
    mock_transport: httpx.MockTransport,
) -> None:
    sink = InMemorySink()
    inspection_queue = InMemoryInspectionQueue(maxsize=16)
    app = create_app(
        _settings(),
        transport=mock_transport,
        sinks=(sink,),
        triggers=(AlwaysTrigger(),),
        inspection_queue=inspection_queue,
    )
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
                "X-Request-ID": "req-stream-1",
                "X-LLM-Obs-Tag-Quant": "Q4_K_M",
            },
            json={
                "model": "Qwen3.5-4B-Q4_K_M.gguf",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "logprobs": True,
            },
        ) as resp:
            body = (await resp.aread()).decode()
            request_id = resp.headers["x-request-id"]
        runtime: ProxyRuntime = app.state.runtime
        await runtime.dispatcher.flush()

    assert resp.status_code == 200
    assert request_id == "req-stream-1"
    assert "text/event-stream" in resp.headers["content-type"]
    assert '"token":"hello"' in body
    assert "data: [DONE]" in body
    assert len(sink.token_metrics) == 1
    assert sink.token_metrics[0].token == "hello"
    assert "entropy" in sink.token_metrics[0].values
    assert sink.token_metrics[0].values["surprisal"] == pytest.approx(0.1)
    assert len(sink.summaries) == 1
    assert sink.summaries[0].request_id == "req-stream-1"
    assert sink.summaries[0].tags == {"quant": "Q4_K_M"}
    assert "mean_entropy" in sink.summaries[0].values
    assert sink.summaries[0].values["perplexity"] == pytest.approx(math.exp(0.1))
    anomalies = inspection_queue.drain_nowait()
    assert len(anomalies) == 1
    assert anomalies[0].reason == "test_trigger"


async def test_streaming_entropy_spike_trigger_from_settings() -> None:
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
                    "delta": {"content": "maybe"},
                    "logprobs": {
                        "content": [
                            {
                                "id": 200,
                                "token": "maybe",
                                "logprob": uniform_lp,
                                "top_logprobs": [
                                    {"id": 200, "token": "maybe", "logprob": uniform_lp},
                                    {"id": 201, "token": "perhaps", "logprob": uniform_lp},
                                    {"id": 202, "token": "likely", "logprob": uniform_lp},
                                    {"id": 203, "token": "possibly", "logprob": uniform_lp},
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

    sink = InMemorySink()
    inspection_queue = InMemoryInspectionQueue(maxsize=16)
    settings = Settings(
        upstream=UpstreamSettings(base_url="http://upstream.test"),
        telemetry=TelemetrySettings(entropy_spike_threshold=1.0),
    )
    app = create_app(
        settings=settings,
        transport=httpx.MockTransport(handler),
        sinks=(sink,),
        inspection_queue=inspection_queue,
    )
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
            headers={"X-Request-ID": "req-entropy-spike", "X-LLM-Obs-Tag-Quant": "Q4_K_M"},
            json={
                "model": "Qwen3.5-4B-Q4_K_M.gguf",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "logprobs": True,
                "top_logprobs": 4,
            },
        ) as resp:
            await resp.aread()
        runtime: ProxyRuntime = app.state.runtime
        await runtime.dispatcher.flush()

    assert len(sink.token_metrics) == 2
    assert sink.token_metrics[0].values["entropy"] < 0.2
    assert sink.token_metrics[1].values["entropy"] == pytest.approx(math.log(4.0))
    assert sink.summaries[0].values["max_entropy"] == pytest.approx(math.log(4.0))
    anomalies = inspection_queue.drain_nowait()
    assert len(anomalies) == 1
    assert anomalies[0].reason == "entropy_spike"
    assert anomalies[0].token_index == 1
    assert anomalies[0].score == pytest.approx(math.log(4.0))
    assert anomalies[0].payload["token"] == "maybe"
    assert anomalies[0].payload["tags"] == {"quant": "Q4_K_M"}
