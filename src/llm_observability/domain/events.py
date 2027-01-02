from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True, frozen=True)
class TopLogprob:
    token: str
    logprob: float
    token_id: int | None = None


@dataclass(slots=True, frozen=True)
class TokenLogprob:
    token: str
    logprob: float
    top_logprobs: tuple[TopLogprob, ...] = ()
    token_id: int | None = None


@dataclass(slots=True, frozen=True)
class TokenEvent:
    request_id: str
    model: str
    token_index: int
    token: str
    timestamp_ns: int
    logprob: TokenLogprob | None = None
    finish_reason: str | None = None


@dataclass(slots=True)
class StreamContext:
    request_id: str
    model: str
    endpoint: str
    started_ns: int
    first_token_ns: int | None = None
    last_token_ns: int | None = None
    token_count: int = 0
    total_proxy_overhead_ns: int = 0
    tags: dict[str, str] = field(default_factory=dict)
    started_wall_ns: int = 0
    request_input: Any = None
    model_parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class TokenMetrics:
    request_id: str
    model: str
    token_index: int
    token: str
    timestamp_ns: int
    proxy_overhead_ns: int
    values: dict[str, float]
    tags: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class StreamSummary:
    request_id: str
    model: str
    endpoint: str
    token_count: int
    duration_ms: float
    ttft_ms: float | None
    mean_tpot_ms: float | None
    mean_proxy_overhead_ms: float
    values: dict[str, float]
    tags: dict[str, str]
    started_wall_ns: int = 0
    request_input: Any = None
    model_parameters: dict[str, Any] = field(default_factory=dict)
    output_text: str | None = None


@dataclass(slots=True, frozen=True)
class MisalignmentResult:
    request_id: str
    model: str
    started_wall_ns: int
    tags: dict[str, str]
    mean: float
    peak: float
    threshold: float
    windows: int
    peak_window_text: str
    probe_model: str
    revision: str
    latency_ms: float

    @property
    def flagged(self) -> bool:
        return self.peak >= self.threshold

    def scores(self) -> dict[str, float]:
        return {
            "misalignment_mean": self.mean,
            "misalignment_peak": self.peak,
            "misalignment_threshold": self.threshold,
            "misalignment_flagged": float(self.flagged),
            "misalignment_latency_ms": self.latency_ms,
        }


@dataclass(slots=True, frozen=True)
class AnomalyEvent:
    request_id: str
    model: str
    reason: str
    score: float
    token_index: int
    timestamp_ns: int
    payload: dict[str, Any] = field(default_factory=dict)
