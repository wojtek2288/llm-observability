import time
from collections.abc import Iterable
from typing import Any

from llm_observability.domain.events import (
    StreamContext,
    StreamSummary,
    TokenEvent,
    TokenMetrics,
)
from llm_observability.metrics.entropy import EntropyMetric
from llm_observability.metrics.latency import LatencyMetric
from llm_observability.metrics.protocol import TokenMetric

NS_PER_MS = 1_000_000.0


class StreamMetricSession:
    __slots__ = ("_context", "_entries", "_tags")

    def __init__(
        self,
        context: StreamContext,
        metrics: tuple[TokenMetric, ...],
    ) -> None:
        self._context = context
        self._tags = dict(context.tags)
        self._entries: tuple[tuple[TokenMetric, Any], ...] = tuple(
            (metric, metric.create_state()) for metric in metrics
        )

    def process_token(
        self,
        event: TokenEvent,
        parse_overhead_ns: int = 0,
    ) -> TokenMetrics:
        started_ns = time.perf_counter_ns()
        values: dict[str, float] = {}
        for metric, state in self._entries:
            metric_values = metric.on_token(event, self._context, state)
            if metric_values:
                values.update(metric_values)
        overhead_ns = parse_overhead_ns + (time.perf_counter_ns() - started_ns)
        self._context.total_proxy_overhead_ns += overhead_ns
        if self._context.first_token_ns is None:
            self._context.first_token_ns = event.timestamp_ns
        self._context.last_token_ns = event.timestamp_ns
        self._context.token_count += 1
        return TokenMetrics(
            request_id=event.request_id,
            model=event.model,
            token_index=event.token_index,
            token=event.token,
            timestamp_ns=event.timestamp_ns,
            proxy_overhead_ns=overhead_ns,
            values=values,
            tags=self._tags,
        )

    def finalize(self, finished_ns: int | None = None) -> StreamSummary:
        end_ns = finished_ns if finished_ns is not None else time.perf_counter_ns()
        values: dict[str, float] = {}
        for metric, state in self._entries:
            metric_values = metric.finalize(self._context, state)
            if metric_values:
                values.update(metric_values)
        ctx = self._context
        duration_ms = (end_ns - ctx.started_ns) / NS_PER_MS
        ttft_ms = (
            (ctx.first_token_ns - ctx.started_ns) / NS_PER_MS
            if ctx.first_token_ns is not None
            else None
        )
        mean_tpot_ms: float | None = None
        if ctx.token_count > 1 and ctx.first_token_ns is not None and ctx.last_token_ns is not None:
            mean_tpot_ms = (
                (ctx.last_token_ns - ctx.first_token_ns) / (ctx.token_count - 1)
            ) / NS_PER_MS
        mean_proxy_overhead_ms = (
            (ctx.total_proxy_overhead_ns / ctx.token_count) / NS_PER_MS
            if ctx.token_count > 0
            else 0.0
        )
        return StreamSummary(
            request_id=ctx.request_id,
            model=ctx.model,
            endpoint=ctx.endpoint,
            token_count=ctx.token_count,
            duration_ms=duration_ms,
            ttft_ms=ttft_ms,
            mean_tpot_ms=mean_tpot_ms,
            mean_proxy_overhead_ms=mean_proxy_overhead_ms,
            values=values,
            tags=dict(ctx.tags),
            started_wall_ns=ctx.started_wall_ns,
            request_input=ctx.request_input,
            model_parameters=dict(ctx.model_parameters),
        )


class MetricPipeline:
    def __init__(self, metrics: Iterable[TokenMetric] = ()) -> None:
        self._metrics: tuple[TokenMetric, ...] = tuple(metrics)

    @classmethod
    def default(cls) -> MetricPipeline:
        return cls(metrics=(LatencyMetric(), EntropyMetric()))

    @property
    def metrics(self) -> tuple[TokenMetric, ...]:
        return self._metrics

    def with_metric(self, metric: TokenMetric) -> MetricPipeline:
        return MetricPipeline((*self._metrics, metric))

    def start_stream(self, context: StreamContext) -> StreamMetricSession:
        return StreamMetricSession(context=context, metrics=self._metrics)
