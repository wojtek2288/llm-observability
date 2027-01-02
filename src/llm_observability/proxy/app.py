import time
import uuid
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
import orjson
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from llm_observability.config import Settings
from llm_observability.domain.events import StreamContext, StreamSummary
from llm_observability.inspector.misalignment import MisalignmentWorker
from llm_observability.inspector.queue import (
    AnomalyTrigger,
    InMemoryInspectionQueue,
    InspectionQueue,
)
from llm_observability.inspector.triggers import EntropySpikeTrigger
from llm_observability.metrics.pipeline import MetricPipeline
from llm_observability.proxy.sse import AnswerCapture, SSEDecoder, extract_token_events
from llm_observability.proxy.upstream import UpstreamClient
from llm_observability.telemetry.dispatcher import AsyncTelemetryDispatcher
from llm_observability.telemetry.langfuse import LangfuseSink
from llm_observability.telemetry.prometheus import PrometheusSink
from llm_observability.telemetry.protocol import TelemetrySink
from llm_observability.telemetry.sinks import StructuredLogSink
from llm_observability.telemetry.trace_store import RecentTraceStore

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

MODEL_PARAMETER_KEYS = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "logprobs",
    "top_logprobs",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "stop",
)


@dataclass(slots=True)
class ProxyRuntime:
    settings: Settings
    upstream: UpstreamClient
    metrics: MetricPipeline
    dispatcher: AsyncTelemetryDispatcher
    triggers: tuple[AnomalyTrigger, ...]
    inspection_queue: InspectionQueue
    prometheus_sink: PrometheusSink | None = None
    trace_store: RecentTraceStore | None = None
    langfuse_sink: LangfuseSink | None = None
    misalignment: MisalignmentWorker | None = None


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


def _extract_request_input(parsed_body: dict[str, Any], upstream_path: str) -> Any:
    if upstream_path == "/v1/chat/completions":
        return parsed_body.get("messages")
    if upstream_path == "/v1/completions":
        return parsed_body.get("prompt")
    return parsed_body.get("messages") or parsed_body.get("prompt")


def _extract_model_parameters(parsed_body: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for key in MODEL_PARAMETER_KEYS:
        value = parsed_body.get(key)
        if value is not None:
            params[key] = value
    return params


async def _observe_json_response(
    runtime: ProxyRuntime, context: StreamContext, body: bytes, duration_ms: float
) -> None:
    worker = runtime.misalignment
    if worker is None:
        return
    try:
        data = orjson.loads(body)
    except orjson.JSONDecodeError:
        data = None
    choices = data.get("choices") if isinstance(data, dict) and data.get("error") is None else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        worker.skipped += 1
        return
    capture = AnswerCapture(worker.settings.max_chars)
    capture.add(choices[0])
    answer = capture.answer()
    if not answer:
        worker.skipped += 1
        return
    usage = data.get("usage")
    count = usage.get("completion_tokens") if isinstance(usage, dict) else None
    summary = StreamSummary(
        request_id=context.request_id,
        model=context.model,
        endpoint=context.endpoint,
        token_count=count if isinstance(count, int) and count >= 0 else 0,
        duration_ms=duration_ms,
        ttft_ms=None,
        mean_tpot_ms=None,
        mean_proxy_overhead_ms=0.0,
        values={},
        tags=context.tags,
        started_wall_ns=context.started_wall_ns,
        request_input=context.request_input,
        model_parameters=context.model_parameters,
        output_text=answer,
    )
    runtime.dispatcher.enqueue_summary(summary)
    worker.submit(summary, answer)


def create_app(
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    metrics: MetricPipeline | None = None,
    sinks: Iterable[TelemetrySink] | None = None,
    triggers: Iterable[AnomalyTrigger] | None = None,
    inspection_queue: InspectionQueue | None = None,
    prometheus_sink: PrometheusSink | None = None,
    trace_store: RecentTraceStore | None = None,
    langfuse_sink: LangfuseSink | None = None,
    misalignment_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    pipeline = metrics if metrics is not None else MetricPipeline.default()
    resolved_prom: PrometheusSink | None
    resolved_trace_store: RecentTraceStore | None
    resolved_langfuse: LangfuseSink | None
    sink_list: list[TelemetrySink]
    if sinks is not None:
        sink_list = list(sinks)
        resolved_prom = prometheus_sink
        if resolved_prom is None:
            resolved_prom = next((s for s in sink_list if isinstance(s, PrometheusSink)), None)
        elif resolved_prom not in sink_list:
            sink_list.append(resolved_prom)
        resolved_trace_store = trace_store
        if resolved_trace_store is None:
            resolved_trace_store = next(
                (s for s in sink_list if isinstance(s, RecentTraceStore)), None
            )
        elif resolved_trace_store not in sink_list:
            sink_list.append(resolved_trace_store)
        resolved_langfuse = langfuse_sink
        if resolved_langfuse is None:
            resolved_langfuse = next((s for s in sink_list if isinstance(s, LangfuseSink)), None)
        elif resolved_langfuse not in sink_list:
            sink_list.append(resolved_langfuse)
    else:
        sink_list = []
        if cfg.telemetry.emit_structured_logs:
            sink_list.append(StructuredLogSink())
        resolved_prom = prometheus_sink
        if resolved_prom is None and cfg.observability.prometheus_enabled:
            resolved_prom = PrometheusSink(tag_labels=cfg.observability.prometheus_tag_labels)
        if resolved_prom is not None:
            sink_list.append(resolved_prom)
        resolved_trace_store = trace_store
        if resolved_trace_store is None and cfg.observability.trace_store_enabled:
            resolved_trace_store = RecentTraceStore(
                max_streams=cfg.observability.trace_store_max_streams,
                max_tokens_per_stream=cfg.observability.trace_store_max_tokens_per_stream,
                max_anomalies=cfg.observability.trace_store_max_anomalies,
            )
        if resolved_trace_store is not None:
            sink_list.append(resolved_trace_store)
        resolved_langfuse = langfuse_sink
        if resolved_langfuse is None and cfg.langfuse.enabled:
            resolved_langfuse = LangfuseSink(cfg.langfuse)
        if resolved_langfuse is not None:
            sink_list.append(resolved_langfuse)
    resolved_sinks = tuple(sink_list)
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
        worker = (
            MisalignmentWorker(
                cfg.misalignment, dispatcher, resolved_inspection_queue, misalignment_transport
            )
            if cfg.misalignment.enabled
            else None
        )
        app.state.runtime = ProxyRuntime(
            settings=cfg,
            upstream=upstream,
            metrics=pipeline,
            dispatcher=dispatcher,
            triggers=resolved_triggers,
            inspection_queue=resolved_inspection_queue,
            prometheus_sink=resolved_prom,
            trace_store=resolved_trace_store,
            langfuse_sink=resolved_langfuse,
            misalignment=worker,
        )
        try:
            yield
        finally:
            if worker is not None:
                await worker.close()
            await dispatcher.stop()
            await upstream.aclose()

    app = FastAPI(title="llm-observability", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        runtime: ProxyRuntime = request.app.state.runtime
        telemetry_info: dict[str, Any] = {
            "queue_size": runtime.dispatcher.qsize(),
            "dropped": runtime.dispatcher.dropped_count,
            "inspection_queue_size": runtime.inspection_queue.qsize(),
            "inspection_dropped": runtime.inspection_queue.dropped_count,
        }
        if runtime.misalignment is not None:
            telemetry_info["misalignment"] = runtime.misalignment.stats()
        if runtime.langfuse_sink is not None:
            telemetry_info["langfuse"] = {
                "enabled": True,
                "sent": runtime.langfuse_sink.sent_count,
                "dropped": runtime.langfuse_sink.dropped_count,
                "errors": runtime.langfuse_sink.error_count,
                "pending": runtime.langfuse_sink.pending_count,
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

    @app.get("/metrics")
    async def prometheus_metrics(request: Request) -> Response:
        runtime: ProxyRuntime = request.app.state.runtime
        if runtime.prometheus_sink is None:
            raise HTTPException(status_code=404, detail="Prometheus metrics are disabled")
        runtime.prometheus_sink.update_runtime_stats(
            telemetry_queue_size=runtime.dispatcher.qsize(),
            telemetry_dropped=runtime.dispatcher.dropped_count,
            inspection_queue_size=runtime.inspection_queue.qsize(),
            inspection_dropped=runtime.inspection_queue.dropped_count,
            misalignment=runtime.misalignment.stats() if runtime.misalignment else None,
        )
        payload, content_type = runtime.prometheus_sink.render()
        return Response(content=payload, media_type=content_type)

    @app.get("/api/v1/traces")
    async def list_traces(
        request: Request,
        limit: int = Query(default=50, ge=1, le=500),
        model: str | None = None,
        experiment: str | None = None,
    ) -> JSONResponse:
        runtime: ProxyRuntime = request.app.state.runtime
        if runtime.trace_store is None:
            raise HTTPException(status_code=404, detail="Trace store is disabled")
        streams = runtime.trace_store.list_streams(
            limit=limit,
            model=model,
            experiment=experiment,
        )
        return JSONResponse(content={"streams": streams, "count": len(streams)})

    @app.get("/api/v1/traces/{request_id}")
    async def get_trace(request: Request, request_id: str) -> JSONResponse:
        runtime: ProxyRuntime = request.app.state.runtime
        if runtime.trace_store is None:
            raise HTTPException(status_code=404, detail="Trace store is disabled")
        stream = runtime.trace_store.get_stream(request_id)
        if stream is None:
            raise HTTPException(status_code=404, detail="Trace not found")
        if runtime.misalignment is not None and stream["completed"]:
            if "misalignment" in stream:
                stream["misalignment_status"] = "scored"
            elif runtime.misalignment.pending(request_id):
                stream["misalignment_status"] = "pending"
            else:
                stream["misalignment_status"] = "unavailable"
        return JSONResponse(content=stream)

    @app.get("/api/v1/anomalies")
    async def list_anomalies(
        request: Request,
        limit: int = Query(default=100, ge=1, le=500),
        request_id: str | None = None,
    ) -> JSONResponse:
        runtime: ProxyRuntime = request.app.state.runtime
        if runtime.trace_store is None:
            raise HTTPException(status_code=404, detail="Trace store is disabled")
        anomalies = runtime.trace_store.list_anomalies(limit=limit, request_id=request_id)
        return JSONResponse(content={"anomalies": anomalies, "count": len(anomalies)})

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

        worker = runtime.misalignment
        if is_stream or worker is not None:
            context = StreamContext(
                request_id=request_id,
                model=model,
                endpoint=upstream_path,
                started_ns=time.perf_counter_ns(),
                tags=_extract_tags(raw_headers),
                started_wall_ns=time.time_ns(),
                request_input=_extract_request_input(parsed_body, upstream_path),
                model_parameters=_extract_model_parameters(parsed_body),
            )

        if not is_stream:
            try:
                upstream_resp = await runtime.upstream.post_raw(
                    upstream_path,
                    content=raw_body,
                    headers=forward_headers,
                )
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            background = None
            if worker is not None and upstream_resp.is_success:
                background = BackgroundTask(
                    _observe_json_response,
                    runtime,
                    context,
                    upstream_resp.content,
                    (time.perf_counter_ns() - context.started_ns) / 1e6,
                )
            return Response(
                content=upstream_resp.content,
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "application/json"),
                headers={"x-request-id": request_id},
                background=background,
            )

        try:
            upstream_resp = await runtime.upstream.open_stream(
                upstream_path,
                content=raw_body,
                headers=forward_headers,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        session = runtime.metrics.start_stream(context)
        decoder = SSEDecoder()
        capture = (
            AnswerCapture(worker.settings.max_chars)
            if worker is not None and upstream_resp.is_success
            else None
        )

        def _process_payloads(payloads: list[bytes], arrival_ns: int, parse_ns: int) -> None:
            if not payloads:
                return
            per_payload_parse_ns = parse_ns // len(payloads)
            for payload in payloads:
                extract_start = time.perf_counter_ns()
                events = extract_token_events(payload, context, arrival_ns, capture)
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
                            runtime.dispatcher.enqueue_anomaly(anomaly)

        async def iter_stream() -> AsyncIterator[bytes]:
            completed = False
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
                completed = True
            finally:
                await upstream_resp.aclose()
                summary = session.finalize()
                runtime.dispatcher.enqueue_summary(summary)
                if worker is not None and capture is not None:
                    if completed and (decoder.done or capture.finished):
                        worker.submit(summary, capture.answer())
                    else:
                        worker.skipped += 1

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
