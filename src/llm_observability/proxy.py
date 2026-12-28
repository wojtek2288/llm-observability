from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from llm_observability.config import Settings

HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
        "accept-encoding",
        "content-encoding",
    }
)


def _filter_headers(headers: httpx.Headers | dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP_HEADERS}


def create_app(
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with httpx.AsyncClient(
            base_url=cfg.upstream_url.rstrip("/"),
            timeout=httpx.Timeout(cfg.timeout_seconds, connect=10.0),
            transport=transport,
        ) as client:
            app.state.client = client
            app.state.settings = cfg
            yield

    app = FastAPI(title="llm-observability", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        client: httpx.AsyncClient = request.app.state.client
        try:
            upstream = await client.get("/health")
            payload: Any
            try:
                payload = upstream.json()
            except ValueError:
                payload = upstream.text
            ok = upstream.status_code == 200
            return JSONResponse(
                status_code=200 if ok else 503,
                content={
                    "status": "ok" if ok else "degraded",
                    "upstream_url": cfg.upstream_url,
                    "upstream_status": upstream.status_code,
                    "upstream": payload,
                },
            )
        except httpx.HTTPError as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unreachable",
                    "upstream_url": cfg.upstream_url,
                    "error": str(exc),
                },
            )

    @app.get("/v1/models")
    async def list_models(request: Request) -> Response:
        client: httpx.AsyncClient = request.app.state.client
        try:
            upstream = await client.get("/v1/models")
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/json"),
        )

    async def _forward_generation(request: Request, upstream_path: str) -> Response:
        client: httpx.AsyncClient = request.app.state.client
        try:
            body: dict[str, Any] = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from exc

        is_stream = bool(body.get("stream", False))
        forward_headers = _filter_headers(dict(request.headers))

        if not is_stream:
            try:
                upstream = await client.post(
                    upstream_path,
                    json=body,
                    headers=forward_headers,
                )
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "application/json"),
            )

        upstream_req = client.build_request(
            "POST",
            upstream_path,
            json=body,
            headers=forward_headers,
        )
        try:
            upstream_resp = await client.send(upstream_req, stream=True)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        async def iter_stream() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    yield chunk
            finally:
                await upstream_resp.aclose()

        response_headers = _filter_headers(upstream_resp.headers)
        response_headers.setdefault("cache-control", "no-cache")
        return StreamingResponse(
            iter_stream(),
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
            headers=response_headers,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await _forward_generation(request, "/v1/chat/completions")

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await _forward_generation(request, "/v1/completions")

    return app


app = create_app()
