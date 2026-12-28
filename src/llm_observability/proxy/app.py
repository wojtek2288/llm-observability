import time
import uuid
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
import orjson
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from llm_observability.config import Settings
from llm_observability.domain.events import StreamContext
from llm_observability.inspector.queue import (
    AnomalyTrigger,
    InMemoryInspectionQueue,
    InspectionQueue,
)
from llm_observability.inspector.triggers import EntropySpikeTrigger
from llm_observability.metrics.pipeline import MetricPipeline
from llm_observability.proxy.sse import SSEDecoder, extract_token_events
from llm_observability.proxy.upstream import UpstreamClient
from llm_observability.telemetry.dispatcher import AsyncTelemetryDispatcher
from llm_observability.telemetry.protocol import TelemetrySink
from llm_observability.telemetry.sinks import StructuredLogSink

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

TAG_HEADER_PREFIX = "x-llm-obs-tag-"


@dataclass(slots=True)
class ProxyRuntime:
    settings: Settings
    upstream: UpstreamClient
    metrics: MetricPipeline
    dispatcher: AsyncTelemetryDispatcher
    triggers: tuple[AnomalyTrigger, ...]
    inspection_queue: InspectionQueue


def _filter_headers(headers: httpx.Headers | dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP_HEADERS}


def _extract_tags(headers: dict[str, str]) -> dict[str, str]:
    tags: dict[str, str] = {}
    for key, value in headers.items():
        lower = key.lower()
        if lower.startswith(TAG_HEADER_PREFIX):
            tag_name = lower.removeprefix(TAG_HEADER_PREFIX)
            if tag_name:
                tags[tag_name] = value
    return tags


def create_app(
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    metrics: MetricPipeline | None = None,
    sinks: Iterable[TelemetrySink] | None = None,
    triggers: Iterable[AnomalyTrigger] | None = None,
    inspection_queue: InspectionQueue | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    pipeline = metrics if metrics is not None else MetricPipeline.default()
    resolved_sinks: tuple[TelemetrySink, ...]
    if sinks is not None:
        resolved_sinks = tuple(sinks)
    elif cfg.telemetry.emit_structured_logs:
        resolved_sinks = (StructuredLogSink(),)
    else:
        resolved_sinks = ()
    resolved_triggers: tuple[AnomalyTrigger, ...]
    if triggers is not None:
        resolved_triggers = tuple(triggers)
    elif cfg.telemetry.entropy_spike_threshold is not None:
        resolved_triggers = (EntropySpikeTrigger(threshold=cfg.telemetry.entropy_spike_threshold),)
    else:
        resolved_triggers = ()
    resolved_inspection_queue: InspectionQueue = (
        inspection_queue
        if inspection_queue is not None
        else InMemoryInspectionQueue(maxsize=cfg.telemetry.inspection_queue_maxsize)
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        upstream = UpstreamClient(cfg.upstream, transport=transport)
        dispatcher = AsyncTelemetryDispatcher(
            sinks=resolved_sinks,
            maxsize=cfg.telemetry.queue_maxsize,
        )
        dispatcher.start()
        app.state.runtime = ProxyRuntime(
            settings=cfg,
            upstream=upstream,
            metrics=pipeline,
            dispatcher=dispatcher,
            triggers=resolved_triggers,
            inspection_queue=resolved_inspection_queue,
        )
        try:
            yield
        finally:
            await dispatcher.stop()
            await upstream.aclose()

    app = FastAPI(title="llm-observability", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        runtime: ProxyRuntime = request.app.state.runtime
        telemetry_info = {
            "queue_size": runtime.dispatcher.qsize(),
            "dropped": runtime.dispatcher.dropped_count,
            "inspection_queue_size": runtime.inspection_queue.qsize(),
            "inspection_dropped": runtime.inspection_queue.dropped_count,
        }
        try:
            upstream_resp = await runtime.upstream.health()
            payload: Any
            try:
                payload = orjson.loads(upstream_resp.content)
            except orjson.JSONDecodeError:
                payload = upstream_resp.text
            ok = upstream_resp.status_code == 200
            return JSONResponse(
                status_code=200 if ok else 503,
                content={
                    "status": "ok" if ok else "degraded",
                    "upstream_url": runtime.upstream.base_url,
                    "upstream_status": upstream_resp.status_code,
                    "upstream": payload,
                    "telemetry": telemetry_info,
                },
            )
        except httpx.HTTPError as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unreachable",
                    "upstream_url": runtime.upstream.base_url,
                    "error": str(exc),
                    "telemetry": telemetry_info,
                },
            )

    @app.get("/v1/models")
    async def list_models(request: Request) -> Response:
        runtime: ProxyRuntime = request.app.state.runtime
        try:
            upstream_resp = await runtime.upstream.list_models()
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type", "application/json"),
        )

    async def _forward_generation(request: Request, upstream_path: str) -> Response:
        runtime: ProxyRuntime = request.app.state.runtime
        raw_body = await request.body()
        try:
            parsed_body = orjson.loads(raw_body)
        except orjson.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
        if not isinstance(parsed_body, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")

        raw_headers = dict(request.headers)
        request_id = raw_headers.get("x-request-id") or uuid.uuid4().hex
        is_stream = bool(parsed_body.get("stream", False))
        raw_model = parsed_body.get("model")
        model = raw_model if isinstance(raw_model, str) and raw_model else "unknown"
        forward_headers = _filter_headers(raw_headers)
        forward_headers.setdefault("content-type", "application/json")

        if not is_stream:
            try:
                upstream_resp = await runtime.upstream.post_raw(
                    upstream_path,
                    content=raw_body,
                    headers=forward_headers,
                )
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            return Response(
                content=upstream_resp.content,
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "application/json"),
                headers={"x-request-id": request_id},
            )

        started_ns = time.perf_counter_ns()
        try:
            upstream_resp = await runtime.upstream.open_stream(
                upstream_path,
                content=raw_body,
                headers=forward_headers,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        context = StreamContext(
            request_id=request_id,
            model=model,
            endpoint=upstream_path,
            started_ns=started_ns,
            tags=_extract_tags(raw_headers),
        )
        session = runtime.metrics.start_stream(context)
        decoder = SSEDecoder()

        def _process_payloads(payloads: list[bytes], arrival_ns: int, parse_ns: int) -> None:
            if not payloads:
                return
            per_payload_parse_ns = parse_ns // len(payloads)
            for payload in payloads:
                extract_start = time.perf_counter_ns()
                events = extract_token_events(payload, context, arrival_ns)
                extract_ns = time.perf_counter_ns() - extract_start
                if not events:
                    continue
                overhead_share_ns = per_payload_parse_ns + (extract_ns // len(events))
                for event in events:
                    token_metrics = session.process_token(
                        event,
                        parse_overhead_ns=overhead_share_ns,
                    )
                    runtime.dispatcher.enqueue_token(token_metrics)
                    for trigger in runtime.triggers:
                        anomaly = trigger.evaluate(token_metrics, context)
                        if anomaly is not None:
                            runtime.inspection_queue.enqueue_nowait(anomaly)

        async def iter_stream() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    arrival_ns = time.perf_counter_ns()
                    yield chunk
                    parse_start = time.perf_counter_ns()
                    payloads = decoder.feed(chunk)
                    parse_ns = time.perf_counter_ns() - parse_start
                    _process_payloads(payloads, arrival_ns, parse_ns)
                flush_start = time.perf_counter_ns()
                trailing = decoder.flush()
                flush_ns = time.perf_counter_ns() - flush_start
                _process_payloads(trailing, flush_start, flush_ns)
            finally:
                await upstream_resp.aclose()
                summary = session.finalize()
                runtime.dispatcher.enqueue_summary(summary)

        response_headers = _filter_headers(upstream_resp.headers)
        response_headers.setdefault("cache-control", "no-cache")
        response_headers["x-request-id"] = request_id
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
