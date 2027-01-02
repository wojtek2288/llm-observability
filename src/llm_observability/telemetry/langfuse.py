import asyncio
import base64
import hashlib
import logging
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx
import orjson

from llm_observability.config import LangfuseSettings
from llm_observability.domain.events import (
    AnomalyEvent,
    MisalignmentResult,
    StreamSummary,
    TokenMetrics,
)

logger = logging.getLogger("llm_observability.langfuse")

NS_PER_MS = 1_000_000.0
NS_PER_SECOND = 1_000_000_000
HEX_CHARS = frozenset("0123456789abcdefABCDEF")
SERVICE_NAME = "llm-observability"
SCOPE_NAME = "llm-observability.proxy"
SCOPE_VERSION = "0.1.0"


@dataclass(slots=True)
class _PendingStream:
    tokens: list[str] = field(default_factory=list)
    token_telemetry: list[dict[str, Any]] = field(default_factory=list)
    tokens_truncated: bool = False
    anomalies: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class _ExportBatch:
    otel_body: bytes | None
    scores_body: bytes | None


def derive_otel_trace_id(request_id: str) -> str:
    if (
        len(request_id) == 32
        and all(ch in HEX_CHARS for ch in request_id)
        and request_id != "0" * 32
    ):
        return request_id.lower()
    digest = hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:32]
    return digest if digest != "0" * 32 else "1" + "0" * 31


def derive_otel_span_id(request_id: str) -> str:
    digest = hashlib.sha256(f"{request_id}:generation".encode()).hexdigest()[:16]
    return digest if digest != "0" * 16 else "1" + "0" * 15


def _ns_to_iso8601(timestamp_ns: int) -> str:
    dt = datetime.fromtimestamp(timestamp_ns / NS_PER_SECOND, tz=UTC)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _attr_str(key: str, value: str) -> dict[str, Any]:
    return {"key": key, "value": {"stringValue": value}}


def _attr_int(key: str, value: int) -> dict[str, Any]:
    return {"key": key, "value": {"intValue": str(value)}}


def _attr_str_array(key: str, values: list[str]) -> dict[str, Any]:
    return {
        "key": key,
        "value": {
            "arrayValue": {
                "values": [{"stringValue": item} for item in values],
            }
        },
    }


def _json_str(value: Any) -> str:
    return orjson.dumps(value).decode("utf-8")


class LangfuseSink:
    def __init__(
        self,
        settings: LangfuseSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not settings.public_key or not settings.secret_key:
            raise ValueError("Langfuse public_key and secret_key must be set when enabled")
        if settings.queue_maxsize < 1:
            raise ValueError("Langfuse queue_maxsize must be at least 1")
        if settings.max_pending_streams < 1:
            raise ValueError("Langfuse max_pending_streams must be at least 1")
        self._settings = settings
        raw_credentials = f"{settings.public_key}:{settings.secret_key}".encode()
        encoded_credentials = base64.b64encode(raw_credentials).decode("ascii")
        self._client = httpx.AsyncClient(
            base_url=settings.host.rstrip("/"),
            timeout=httpx.Timeout(settings.timeout_seconds),
            headers={
                "Authorization": f"Basic {encoded_credentials}",
                "Content-Type": "application/json",
                "x-langfuse-ingestion-version": "4",
            },
            transport=transport,
        )
        self._pending: OrderedDict[str, _PendingStream] = OrderedDict()
        self._send_queue: asyncio.Queue[_ExportBatch | None] = asyncio.Queue(
            maxsize=settings.queue_maxsize
        )
        self._sender_task: asyncio.Task[None] | None = None
        self._sent_count = 0
        self._dropped_count = 0
        self._error_count = 0

    @property
    def sent_count(self) -> int:
        return self._sent_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    @property
    def error_count(self) -> int:
        return self._error_count

    @property
    def pending_count(self) -> int:
        return self._send_queue.qsize()

    def _get_or_create_pending(self, request_id: str) -> _PendingStream:
        pending = self._pending.get(request_id)
        if pending is not None:
            self._pending.move_to_end(request_id)
            return pending
        while len(self._pending) >= self._settings.max_pending_streams:
            self._pending.popitem(last=False)
        pending = _PendingStream()
        self._pending[request_id] = pending
        return pending

    def _ensure_sender(self) -> None:
        if self._sender_task is None or self._sender_task.done():
            self._sender_task = asyncio.create_task(self._sender_loop(), name="langfuse-sender")

    async def emit_token(self, metrics: TokenMetrics) -> None:
        if not self._settings.capture_output and not self._settings.capture_token_telemetry:
            return
        pending = self._get_or_create_pending(metrics.request_id)
        if self._settings.capture_output:
            pending.tokens.append(metrics.token)
        if self._settings.capture_token_telemetry:
            if len(pending.token_telemetry) < self._settings.max_tokens_per_trace:
                entry: dict[str, Any] = {
                    "i": metrics.token_index,
                    "t": metrics.token,
                }
                for key in ("entropy", "surprisal", "top_k_mass", "tpot_ms"):
                    val = metrics.values.get(key)
                    if val is not None and math.isfinite(val):
                        entry[key] = round(val, 6)
                pending.token_telemetry.append(entry)
            else:
                pending.tokens_truncated = True

    async def emit_anomaly(self, event: AnomalyEvent) -> None:
        if event.reason == "goal_driven_misalignment":
            return
        pending = self._get_or_create_pending(event.request_id)
        pending.anomalies.append(
            {
                "reason": event.reason,
                "score": round(event.score, 6),
                "token_index": event.token_index,
                "token": event.payload.get("token"),
            }
        )

    async def emit_summary(self, summary: StreamSummary) -> None:
        pending = self._pending.pop(summary.request_id, None) or _PendingStream()
        self._enqueue(self._build_export_batch(summary, pending))

    async def emit_misalignment(self, result: MisalignmentResult) -> None:
        scores = self._build_scores(
            derive_otel_trace_id(result.request_id),
            derive_otel_span_id(result.request_id),
            time.time_ns(),
            result.scores(),
        )
        self._enqueue(_ExportBatch(otel_body=None, scores_body=scores))

    def _enqueue(self, batch: _ExportBatch) -> None:
        self._ensure_sender()
        try:
            self._send_queue.put_nowait(batch)
        except asyncio.QueueFull:
            self._dropped_count += 1

    def _build_export_batch(
        self,
        summary: StreamSummary,
        pending: _PendingStream,
    ) -> _ExportBatch:
        trace_id = derive_otel_trace_id(summary.request_id)
        span_id = derive_otel_span_id(summary.request_id)
        duration_ns = max(0, int(summary.duration_ms * NS_PER_MS))
        if summary.started_wall_ns > 0:
            start_ns = summary.started_wall_ns
            end_ns = start_ns + duration_ns
        else:
            end_ns = time.time_ns()
            start_ns = max(0, end_ns - duration_ns)

        anomaly_count = len(pending.anomalies)
        trace_name = summary.tags.get("experiment") or summary.endpoint
        tags = [f"{key}:{value}" for key, value in sorted(summary.tags.items())]
        if anomaly_count > 0:
            tags.append("anomaly")

        attributes: list[dict[str, Any]] = [
            _attr_str("langfuse.observation.type", "generation"),
            _attr_str("langfuse.observation.model.name", summary.model),
            _attr_str("gen_ai.request.model", summary.model),
            _attr_int("gen_ai.usage.output_tokens", summary.token_count),
            _attr_str(
                "langfuse.observation.usage_details",
                _json_str({"output": summary.token_count, "total": summary.token_count}),
            ),
            _attr_str("langfuse.observation.level", "WARNING" if anomaly_count > 0 else "DEFAULT"),
            _attr_str("langfuse.trace.name", trace_name),
            _attr_str("langfuse.trace.metadata.request_id", summary.request_id),
            _attr_str("langfuse.trace.metadata.endpoint", summary.endpoint),
        ]
        if tags:
            attributes.append(_attr_str_array("langfuse.trace.tags", tags))
        for tag_key, tag_value in sorted(summary.tags.items()):
            attributes.append(_attr_str(f"langfuse.trace.metadata.{tag_key}", tag_value))

        if summary.ttft_ms is not None and math.isfinite(summary.ttft_ms):
            completion_start_ns = start_ns + max(0, int(summary.ttft_ms * NS_PER_MS))
            attributes.append(
                _attr_str(
                    "langfuse.observation.completion_start_time",
                    _ns_to_iso8601(completion_start_ns),
                )
            )

        if self._settings.capture_input and summary.request_input is not None:
            serialized_input = _json_str(summary.request_input)
            attributes.append(_attr_str("langfuse.trace.input", serialized_input))
            attributes.append(_attr_str("langfuse.observation.input", serialized_input))

        if self._settings.capture_output:
            output_text = summary.output_text or "".join(pending.tokens)
            attributes.append(_attr_str("langfuse.trace.output", output_text))
            attributes.append(_attr_str("langfuse.observation.output", output_text))

        if summary.model_parameters:
            attributes.append(
                _attr_str(
                    "langfuse.observation.model.parameters",
                    _json_str(summary.model_parameters),
                )
            )

        summary_metadata: dict[str, Any] = {
            "request_id": summary.request_id,
            "endpoint": summary.endpoint,
            "token_count": summary.token_count,
            "duration_ms": round(summary.duration_ms, 4),
            "ttft_ms": round(summary.ttft_ms, 4) if summary.ttft_ms is not None else None,
            "mean_tpot_ms": (
                round(summary.mean_tpot_ms, 4) if summary.mean_tpot_ms is not None else None
            ),
            "mean_proxy_overhead_ms": round(summary.mean_proxy_overhead_ms, 6),
            "anomaly_count": anomaly_count,
            "tokens_truncated": pending.tokens_truncated,
        }
        for metric_key, metric_value in summary.values.items():
            if math.isfinite(metric_value):
                summary_metadata[metric_key] = round(metric_value, 6)
        attributes.append(
            _attr_str("langfuse.observation.metadata.summary", _json_str(summary_metadata))
        )

        if pending.anomalies:
            attributes.append(
                _attr_str(
                    "langfuse.observation.metadata.anomalies",
                    _json_str(pending.anomalies),
                )
            )
        if self._settings.capture_token_telemetry and pending.token_telemetry:
            attributes.append(
                _attr_str(
                    "langfuse.observation.metadata.tokens",
                    _json_str(pending.token_telemetry),
                )
            )

        otel_payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            _attr_str("service.name", SERVICE_NAME),
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {
                                "name": SCOPE_NAME,
                                "version": SCOPE_VERSION,
                            },
                            "spans": [
                                {
                                    "traceId": trace_id,
                                    "spanId": span_id,
                                    "name": f"{summary.model}:{summary.endpoint}",
                                    "kind": 1,
                                    "startTimeUnixNano": str(start_ns),
                                    "endTimeUnixNano": str(end_ns),
                                    "attributes": attributes,
                                }
                            ],
                        }
                    ],
                }
            ]
        }

        score_values: dict[str, float] = {
            "duration_ms": summary.duration_ms,
            "mean_proxy_overhead_ms": summary.mean_proxy_overhead_ms,
            "anomaly_count": float(anomaly_count),
        }
        if summary.ttft_ms is not None:
            score_values["ttft_ms"] = summary.ttft_ms
        if summary.mean_tpot_ms is not None:
            score_values["mean_tpot_ms"] = summary.mean_tpot_ms
        for metric_key, metric_value in summary.values.items():
            score_values[metric_key] = metric_value

        return _ExportBatch(
            otel_body=orjson.dumps(otel_payload),
            scores_body=self._build_scores(trace_id, span_id, end_ns, score_values),
        )

    @staticmethod
    def _build_scores(
        trace_id: str, span_id: str, end_ns: int, score_values: dict[str, float]
    ) -> bytes | None:
        score_timestamp = _ns_to_iso8601(end_ns)
        score_events: list[dict[str, Any]] = []
        for score_name, score_value in sorted(score_values.items()):
            if not math.isfinite(score_value):
                continue
            event_id = f"{trace_id}-{score_name}"
            score_events.append(
                {
                    "id": event_id,
                    "type": "score-create",
                    "timestamp": score_timestamp,
                    "body": {
                        "id": event_id,
                        "traceId": trace_id,
                        "observationId": span_id,
                        "name": score_name,
                        "value": round(float(score_value), 6),
                        "dataType": "NUMERIC",
                    },
                }
            )

        return orjson.dumps({"batch": score_events}) if score_events else None

    async def _send_batch(self, batch: _ExportBatch) -> None:
        ok = True
        if batch.otel_body is not None:
            try:
                otel_resp = await self._client.post(
                    "/api/public/otel/v1/traces",
                    content=batch.otel_body,
                )
                if not (200 <= otel_resp.status_code < 300):
                    ok = False
                    logger.warning(
                        "Langfuse OTLP trace export failed with status %s: %s",
                        otel_resp.status_code,
                        otel_resp.text[:300],
                    )
            except httpx.HTTPError as exc:
                ok = False
                logger.warning("Langfuse OTLP trace export error: %s", exc)

        if ok and batch.scores_body is not None:
            try:
                scores_resp = await self._client.post(
                    "/api/public/ingestion",
                    content=batch.scores_body,
                )
                if not (200 <= scores_resp.status_code < 300):
                    ok = False
                    logger.warning(
                        "Langfuse score export failed with status %s: %s",
                        scores_resp.status_code,
                        scores_resp.text[:300],
                    )
                elif scores_resp.status_code == 207:
                    try:
                        parsed = orjson.loads(scores_resp.content)
                    except orjson.JSONDecodeError:
                        parsed = {}
                    errors = parsed.get("errors") if isinstance(parsed, dict) else None
                    if errors:
                        ok = False
                        logger.warning("Langfuse score batch partial errors: %s", errors)
            except httpx.HTTPError as exc:
                ok = False
                logger.warning("Langfuse score export error: %s", exc)

        if ok:
            self._sent_count += 1
        else:
            self._error_count += 1

    async def _sender_loop(self) -> None:
        while True:
            batch = await self._send_queue.get()
            try:
                if batch is None:
                    return
                await self._send_batch(batch)
            except Exception:
                self._error_count += 1
                logger.exception("Unexpected error exporting telemetry to Langfuse")
            finally:
                self._send_queue.task_done()

    async def flush(self) -> None:
        if self._sender_task is not None and not self._sender_task.done():
            await self._send_queue.join()

    async def close(self) -> None:
        if self._sender_task is not None and not self._sender_task.done():
            try:
                await asyncio.wait_for(self._send_queue.put(None), timeout=1.0)
                await asyncio.wait_for(
                    self._sender_task,
                    timeout=max(2.0, self._settings.timeout_seconds),
                )
            except TimeoutError:
                self._sender_task.cancel()
            self._sender_task = None
        await self._client.aclose()
