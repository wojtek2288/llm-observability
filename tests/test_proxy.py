import json

import httpx
import pytest

from llm_observability.config import Settings
from llm_observability.proxy import create_app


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
            payload = json.loads(request.content)
            if payload.get("stream"):
                chunk = json.dumps(
                    {
                        "id": "1",
                        "choices": [
                            {
                                "delta": {"content": "hello"},
                                "logprobs": {"content": [{"token": "hello", "logprob": -0.1}]},
                            }
                        ],
                    },
                    separators=(",", ":"),
                )
                sse = f"data: {chunk}\n\ndata: [DONE]\n\n".encode()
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


async def test_health(mock_transport: httpx.MockTransport) -> None:
    app = create_app(Settings(upstream_url="http://upstream.test"), transport=mock_transport)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


async def test_list_models(mock_transport: httpx.MockTransport) -> None:
    app = create_app(Settings(upstream_url="http://upstream.test"), transport=mock_transport)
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
    app = create_app(Settings(upstream_url="http://upstream.test"), transport=mock_transport)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "Qwen3.5-4B-Q4_K_M.gguf",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "hello"


async def test_chat_completions_streaming(mock_transport: httpx.MockTransport) -> None:
    app = create_app(Settings(upstream_url="http://upstream.test"), transport=mock_transport)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
        client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "Qwen3.5-4B-Q4_K_M.gguf",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "logprobs": True,
            },
        ) as resp,
    ):
        body = (await resp.aread()).decode()
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert '"token":"hello"' in body
    assert "data: [DONE]" in body
