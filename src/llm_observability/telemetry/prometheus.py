import re
from collections.abc import Iterable, Mapping

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from llm_observability.domain.events import (
    AnomalyEvent,
    MisalignmentResult,
    StreamSummary,
    TokenMetrics,
)

NS_PER_SEC = 1_000_000_000.0
MS_PER_SEC = 1_000.0
DEFAULT_TAG_VALUE = "none"
RESERVED_LABELS = frozenset({"model", "endpoint", "reason"})
LABEL_SANITIZE_PATTERN = re.compile(r"[^a-zA-Z0-9_]")

ENTROPY_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
SURPRISAL_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0)
TOP_K_MASS_BUCKETS = (0.1, 0.25, 0.5, 0.7, 0.85, 0.9, 0.95, 0.99, 1.0)
TPOT_BUCKETS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
PROXY_OVERHEAD_BUCKETS = (1e-5, 2.5e-5, 5e-5, 7.5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 5e-3)
STREAM_TOKENS_BUCKETS = (1.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0)
DURATION_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
TTFT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
PERPLEXITY_BUCKETS = (1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 25.0, 100.0)
THROUGHPUT_BUCKETS = (5.0, 10.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 500.0)
ANOMALY_SCORE_BUCKETS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)


def _normalize_tag_labels(tag_labels: Iterable[str]) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    seen_labels: set[str] = set()
    for raw in tag_labels:
        tag_key = raw.strip().lower()
        if not tag_key:
            continue
        label_name = LABEL_SANITIZE_PATTERN.sub("_", tag_key)
        if not label_name or label_name[0].isdigit():
            label_name = f"tag_{label_name}"
        if label_name in RESERVED_LABELS or label_name in seen_labels:
            continue
        seen_labels.add(label_name)
        pairs.append((tag_key, label_name))
    return tuple(pairs)


class PrometheusSink:
    def __init__(
        self,
        registry: CollectorRegistry | None = None,
        tag_labels: Iterable[str] = ("quant", "experiment"),
    ) -> None:
        self._registry = registry if registry is not None else CollectorRegistry()
        self._tag_pairs = _normalize_tag_labels(tag_labels)
        tag_label_names = tuple(label_name for _, label_name in self._tag_pairs)
        token_labels = ("model", *tag_label_names)
        stream_labels = ("model", "endpoint", *tag_label_names)
        anomaly_labels = ("model", "reason", *tag_label_names)

        self._tokens_total = Counter(
            "llm_obs_tokens_total",
            "Total tokens observed across streaming LLM responses",
            labelnames=token_labels,
            registry=self._registry,
        )
        self._token_entropy = Histogram(
            "llm_obs_token_entropy_nats",
            "Per-token top-k Shannon entropy in nats",
            labelnames=token_labels,
            buckets=ENTROPY_BUCKETS,
            registry=self._registry,
        )
        self._token_surprisal = Histogram(
            "llm_obs_token_surprisal_nats",
            "Per-token surprisal (-log p) in nats",
            labelnames=token_labels,
            buckets=SURPRISAL_BUCKETS,
            registry=self._registry,
        )
        self._token_top_k_mass = Histogram(
            "llm_obs_token_top_k_mass_ratio",
            "Probability mass captured by top-k logprobs",
            labelnames=token_labels,
            buckets=TOP_K_MASS_BUCKETS,
            registry=self._registry,
        )
        self._token_tpot = Histogram(
            "llm_obs_token_tpot_seconds",
            "Time per output token in seconds",
            labelnames=token_labels,
            buckets=TPOT_BUCKETS,
            registry=self._registry,
        )
        self._proxy_overhead = Histogram(
            "llm_obs_proxy_overhead_seconds",
            "Hot-path proxy processing overhead per token in seconds",
            labelnames=token_labels,
            buckets=PROXY_OVERHEAD_BUCKETS,
            registry=self._registry,
        )

        self._streams_total = Counter(
            "llm_obs_streams_total",
            "Total completed streaming LLM requests",
            labelnames=stream_labels,
            registry=self._registry,
        )
        self._stream_tokens = Histogram(
            "llm_obs_stream_tokens",
            "Total tokens generated per stream",
            labelnames=stream_labels,
            buckets=STREAM_TOKENS_BUCKETS,
            registry=self._registry,
        )
        self._stream_duration = Histogram(
            "llm_obs_stream_duration_seconds",
            "End-to-end streaming duration in seconds",
            labelnames=stream_labels,
            buckets=DURATION_BUCKETS,
            registry=self._registry,
        )
        self._stream_ttft = Histogram(
            "llm_obs_stream_ttft_seconds",
            "Time to first token in seconds",
            labelnames=stream_labels,
            buckets=TTFT_BUCKETS,
            registry=self._registry,
        )
        self._stream_mean_entropy = Histogram(
            "llm_obs_stream_mean_entropy_nats",
            "Mean token entropy per completed stream in nats",
            labelnames=stream_labels,
            buckets=ENTROPY_BUCKETS,
            registry=self._registry,
        )
        self._stream_max_entropy = Histogram(
            "llm_obs_stream_max_entropy_nats",
            "Maximum token entropy per completed stream in nats",
            labelnames=stream_labels,
            buckets=ENTROPY_BUCKETS,
            registry=self._registry,
        )
        self._stream_perplexity = Histogram(
            "llm_obs_stream_perplexity",
            "Perplexity per completed stream",
            labelnames=stream_labels,
            buckets=PERPLEXITY_BUCKETS,
            registry=self._registry,
        )
        self._stream_throughput = Histogram(
            "llm_obs_stream_tokens_per_second",
            "Token generation throughput per completed stream",
            labelnames=stream_labels,
            buckets=THROUGHPUT_BUCKETS,
            registry=self._registry,
        )

        self._last_stream_mean_entropy = Gauge(
            "llm_obs_last_stream_mean_entropy_nats",
            "Most recent stream mean entropy in nats",
            labelnames=token_labels,
            registry=self._registry,
        )
        self._last_stream_max_entropy = Gauge(
            "llm_obs_last_stream_max_entropy_nats",
            "Most recent stream peak entropy in nats",
            labelnames=token_labels,
            registry=self._registry,
        )
        self._last_stream_perplexity = Gauge(
            "llm_obs_last_stream_perplexity",
            "Most recent stream perplexity",
            labelnames=token_labels,
            registry=self._registry,
        )

        self._anomalies_total = Counter(
            "llm_obs_anomalies_total",
            "Total anomaly events emitted by triggers",
            labelnames=anomaly_labels,
            registry=self._registry,
        )
        self._misalignment_peak = Histogram(
            "llm_obs_misalignment_peak",
            "Calibrated goal-driven misalignment probability of the peak window",
            labelnames=token_labels,
            buckets=(0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
            registry=self._registry,
        )
        self._last_misalignment_peak = Gauge(
            "llm_obs_last_misalignment_peak",
            "Peak probability of the last scored response",
            labelnames=token_labels,
            registry=self._registry,
        )
        self._last_misalignment_mean = Gauge(
            "llm_obs_last_misalignment_mean",
            "Assistant-mean probability of the last scored response",
            labelnames=token_labels,
            registry=self._registry,
        )
        self._last_misalignment_flag = Gauge(
            "llm_obs_last_misalignment_flag_timestamp_seconds",
            "Unix time of the last response crossing the misalignment threshold",
            labelnames=token_labels,
            registry=self._registry,
        )
        self._misalignment_latency = Histogram(
            "llm_obs_misalignment_latency_seconds",
            "Time from completion to probe result, including queueing",
            labelnames=token_labels,
            buckets=(*TTFT_BUCKETS, 10.0, 30.0, 60.0, 120.0, 300.0),
            registry=self._registry,
        )
        self._misalignment_stats = {
            key: Gauge(
                f"llm_obs_misalignment_{key}" + ("" if key == "queue_size" else "_total"),
                description,
                registry=self._registry,
            )
            for key, description in (
                ("queue_size", "Responses waiting for misalignment scoring"),
                ("errors", "Failed misalignment requests"),
                ("skipped", "Unsupported or incomplete responses skipped by the probe"),
                ("dropped", "Misalignment jobs dropped due to queue backpressure"),
            )
        }
        self._anomaly_score = Histogram(
            "llm_obs_anomaly_score",
            "Distribution of anomaly trigger scores",
            labelnames=anomaly_labels,
            buckets=ANOMALY_SCORE_BUCKETS,
            registry=self._registry,
        )

        self._telemetry_queue_size = Gauge(
            "llm_obs_telemetry_queue_size",
            "Current depth of the async telemetry dispatcher queue",
            registry=self._registry,
        )
        self._telemetry_dropped = Gauge(
            "llm_obs_telemetry_dropped_total",
            "Total telemetry items dropped due to queue backpressure",
            registry=self._registry,
        )
        self._inspection_queue_size = Gauge(
            "llm_obs_inspection_queue_size",
            "Current depth of the cold-path anomaly inspection queue",
            registry=self._registry,
        )
        self._inspection_dropped = Gauge(
            "llm_obs_inspection_dropped_total",
            "Total anomaly events dropped due to inspection queue backpressure",
            registry=self._registry,
        )

    @property
    def registry(self) -> CollectorRegistry:
        return self._registry

    @property
    def tag_labels(self) -> tuple[str, ...]:
        return tuple(label_name for _, label_name in self._tag_pairs)

    def _tag_values(self, tags: Mapping[str, str]) -> tuple[str, ...]:
        return tuple(tags.get(tag_key) or DEFAULT_TAG_VALUE for tag_key, _ in self._tag_pairs)

    async def emit_token(self, metrics: TokenMetrics) -> None:
        labels = (metrics.model, *self._tag_values(metrics.tags))
        self._tokens_total.labels(*labels).inc()
        self._proxy_overhead.labels(*labels).observe(metrics.proxy_overhead_ns / NS_PER_SEC)

        values = metrics.values
        entropy = values.get("entropy")
        if entropy is not None:
            self._token_entropy.labels(*labels).observe(entropy)
        surprisal = values.get("surprisal")
        if surprisal is not None:
            self._token_surprisal.labels(*labels).observe(surprisal)
        top_k_mass = values.get("top_k_mass")
        if top_k_mass is not None:
            self._token_top_k_mass.labels(*labels).observe(top_k_mass)
        tpot_ms = values.get("tpot_ms")
        if tpot_ms is not None:
            self._token_tpot.labels(*labels).observe(tpot_ms / MS_PER_SEC)

    async def emit_summary(self, summary: StreamSummary) -> None:
        if summary.output_text is not None:
            return
        tag_vals = self._tag_values(summary.tags)
        stream_labels = (summary.model, summary.endpoint, *tag_vals)
        token_labels = (summary.model, *tag_vals)

        self._streams_total.labels(*stream_labels).inc()
        self._stream_tokens.labels(*stream_labels).observe(summary.token_count)
        self._stream_duration.labels(*stream_labels).observe(summary.duration_ms / MS_PER_SEC)
        if summary.ttft_ms is not None:
            self._stream_ttft.labels(*stream_labels).observe(summary.ttft_ms / MS_PER_SEC)

        values = summary.values
        mean_entropy = values.get("mean_entropy")
        if mean_entropy is not None:
            self._stream_mean_entropy.labels(*stream_labels).observe(mean_entropy)
            self._last_stream_mean_entropy.labels(*token_labels).set(mean_entropy)
        max_entropy = values.get("max_entropy")
        if max_entropy is not None:
            self._stream_max_entropy.labels(*stream_labels).observe(max_entropy)
            self._last_stream_max_entropy.labels(*token_labels).set(max_entropy)
        perplexity = values.get("perplexity")
        if perplexity is not None:
            self._stream_perplexity.labels(*stream_labels).observe(perplexity)
            self._last_stream_perplexity.labels(*token_labels).set(perplexity)
        tps = values.get("tokens_per_second")
        if tps is not None:
            self._stream_throughput.labels(*stream_labels).observe(tps)

    async def emit_misalignment(self, result: MisalignmentResult) -> None:
        labels = (result.model, *self._tag_values(result.tags))
        self._misalignment_peak.labels(*labels).observe(result.peak)
        self._last_misalignment_peak.labels(*labels).set(result.peak)
        self._last_misalignment_mean.labels(*labels).set(result.mean)
        if result.flagged:
            self._last_misalignment_flag.labels(*labels).set_to_current_time()
        self._misalignment_latency.labels(*labels).observe(result.latency_ms / MS_PER_SEC)

    async def emit_anomaly(self, event: AnomalyEvent) -> None:
        raw_tags = event.payload.get("tags")
        tags: Mapping[str, str] = raw_tags if isinstance(raw_tags, Mapping) else {}
        labels = (event.model, event.reason, *self._tag_values(tags))
        self._anomalies_total.labels(*labels).inc()
        self._anomaly_score.labels(*labels).observe(event.score)

    def update_runtime_stats(
        self,
        *,
        telemetry_queue_size: int,
        telemetry_dropped: int,
        inspection_queue_size: int,
        inspection_dropped: int,
        misalignment: dict[str, int] | None = None,
    ) -> None:
        self._telemetry_queue_size.set(telemetry_queue_size)
        self._telemetry_dropped.set(telemetry_dropped)
        self._inspection_queue_size.set(inspection_queue_size)
        self._inspection_dropped.set(inspection_dropped)
        if misalignment is not None:
            for key, metric in self._misalignment_stats.items():
                metric.set(misalignment[key])

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self._registry), CONTENT_TYPE_LATEST

    async def close(self) -> None:
        return None
