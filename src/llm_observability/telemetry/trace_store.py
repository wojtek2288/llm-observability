import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

from llm_observability.domain.events import (
    AnomalyEvent,
    MisalignmentResult,
    StreamSummary,
    TokenMetrics,
)

NS_PER_MS = 1_000_000.0


@dataclass(slots=True)
class _StreamTrace:
    request_id: str
    model: str
    tags: dict[str, str] = field(default_factory=dict)
    endpoint: str = ""
    token_count: int = 0
    duration_ms: float | None = None
    ttft_ms: float | None = None
    mean_tpot_ms: float | None = None
    mean_proxy_overhead_ms: float | None = None
    summary_values: dict[str, float] = field(default_factory=dict)
    completed: bool = False
    completed_at: float | None = None
    request_input: Any = None
    started_wall_ns: int = 0
    output_text: str | None = None
    misalignment: MisalignmentResult | None = None
    tokens_truncated: bool = False
    tokens: list[dict[str, Any]] = field(default_factory=list)
    anomalies: list[dict[str, Any]] = field(default_factory=list)


def _serialize_anomaly(event: AnomalyEvent) -> dict[str, Any]:
    return {
        "request_id": event.request_id,
        "model": event.model,
        "reason": event.reason,
        "score": event.score,
        "token_index": event.token_index,
        "timestamp_ns": event.timestamp_ns,
        "payload": dict(event.payload),
    }


class RecentTraceStore:
    def __init__(
        self,
        max_streams: int = 200,
        max_tokens_per_stream: int = 2048,
        max_anomalies: int = 500,
    ) -> None:
        if max_streams < 1:
            raise ValueError("max_streams must be at least 1")
        if max_tokens_per_stream < 1:
            raise ValueError("max_tokens_per_stream must be at least 1")
        if max_anomalies < 1:
            raise ValueError("max_anomalies must be at least 1")
        self._max_streams = max_streams
        self._max_tokens_per_stream = max_tokens_per_stream
        self._streams: OrderedDict[str, _StreamTrace] = OrderedDict()
        self._anomalies: deque[dict[str, Any]] = deque(maxlen=max_anomalies)

    def _get_or_create_stream(
        self,
        request_id: str,
        model: str,
        tags: dict[str, str],
    ) -> _StreamTrace:
        trace = self._streams.get(request_id)
        if trace is not None:
            self._streams.move_to_end(request_id)
            if tags and not trace.tags:
                trace.tags = dict(tags)
            return trace
        while len(self._streams) >= self._max_streams:
            self._streams.popitem(last=False)
        trace = _StreamTrace(request_id=request_id, model=model, tags=dict(tags))
        self._streams[request_id] = trace
        return trace

    async def emit_token(self, metrics: TokenMetrics) -> None:
        if metrics.token_index == 0:
            previous = self._streams.get(metrics.request_id)
            if previous is not None and previous.completed:
                del self._streams[metrics.request_id]
        trace = self._get_or_create_stream(metrics.request_id, metrics.model, metrics.tags)
        if len(trace.tokens) < self._max_tokens_per_stream:
            trace.tokens.append(
                {
                    "token_index": metrics.token_index,
                    "token": metrics.token,
                    "proxy_overhead_ms": metrics.proxy_overhead_ns / NS_PER_MS,
                    "values": dict(metrics.values),
                }
            )
        else:
            trace.tokens_truncated = True
        trace.token_count = max(trace.token_count, metrics.token_index + 1)

    async def emit_summary(self, summary: StreamSummary) -> None:
        if summary.output_text is not None:
            self._streams.pop(summary.request_id, None)
        trace = self._get_or_create_stream(summary.request_id, summary.model, summary.tags)
        trace.model = summary.model
        trace.endpoint = summary.endpoint
        trace.token_count = summary.token_count
        trace.duration_ms = summary.duration_ms
        trace.ttft_ms = summary.ttft_ms
        trace.mean_tpot_ms = summary.mean_tpot_ms
        trace.mean_proxy_overhead_ms = summary.mean_proxy_overhead_ms
        trace.summary_values = dict(summary.values)
        trace.tags = dict(summary.tags)
        trace.request_input = summary.request_input
        trace.started_wall_ns = summary.started_wall_ns
        trace.output_text = summary.output_text
        trace.misalignment = None
        trace.completed = True
        trace.completed_at = time.time()

    async def emit_misalignment(self, result: MisalignmentResult) -> None:
        trace = self._streams.get(result.request_id)
        if trace is not None and trace.started_wall_ns == result.started_wall_ns:
            trace.misalignment = result
            trace.summary_values.update(result.scores())

    async def emit_anomaly(self, event: AnomalyEvent) -> None:
        serialized = _serialize_anomaly(event)
        self._anomalies.append(serialized)
        if event.reason == "goal_driven_misalignment":
            existing = self._streams.get(event.request_id)
            if existing and existing.started_wall_ns == event.payload.get("started_wall_ns"):
                existing.anomalies.append(serialized)
            return
        raw_tags = event.payload.get("tags")
        tags = {str(k): str(v) for k, v in raw_tags.items()} if isinstance(raw_tags, dict) else {}
        trace = self._get_or_create_stream(event.request_id, event.model, tags)
        trace.anomalies.append(serialized)

    def _serialize_stream_header(self, trace: _StreamTrace) -> dict[str, Any]:
        return {
            "request_id": trace.request_id,
            "model": trace.model,
            "endpoint": trace.endpoint,
            "completed": trace.completed,
            "completed_at": trace.completed_at,
            "token_count": trace.token_count,
            "duration_ms": trace.duration_ms,
            "ttft_ms": trace.ttft_ms,
            "mean_tpot_ms": trace.mean_tpot_ms,
            "mean_proxy_overhead_ms": trace.mean_proxy_overhead_ms,
            "values": dict(trace.summary_values),
            "tags": dict(trace.tags),
            "anomaly_count": len(trace.anomalies),
            "tokens_truncated": trace.tokens_truncated,
        }

    def list_streams(
        self,
        *,
        limit: int = 50,
        model: str | None = None,
        experiment: str | None = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for trace in reversed(self._streams.values()):
            if model is not None and trace.model != model:
                continue
            if experiment is not None and trace.tags.get("experiment") != experiment:
                continue
            results.append(self._serialize_stream_header(trace))
            if len(results) >= limit:
                break
        return results

    def get_stream(self, request_id: str) -> dict[str, Any] | None:
        trace = self._streams.get(request_id)
        if trace is None:
            return None
        payload = self._serialize_stream_header(trace)
        if trace.request_input is not None:
            payload["input"] = trace.request_input
        payload["text"] = trace.output_text or "".join(item["token"] for item in trace.tokens)
        if trace.misalignment is not None:
            result = trace.misalignment
            payload["misalignment"] = {
                "mean": result.mean,
                "peak": result.peak,
                "threshold": result.threshold,
                "flagged": result.flagged,
                "windows": result.windows,
                "peak_window_text": result.peak_window_text,
                "probe_model": result.probe_model,
                "revision": result.revision,
                "latency_ms": result.latency_ms,
            }
        payload["tokens"] = list(trace.tokens)
        payload["anomalies"] = list(trace.anomalies)
        return payload

    def list_anomalies(
        self,
        *,
        limit: int = 100,
        request_id: str | None = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for event in reversed(self._anomalies):
            if request_id is not None and event["request_id"] != request_id:
                continue
            results.append(dict(event))
            if len(results) >= limit:
                break
        return results

    async def close(self) -> None:
        return None
