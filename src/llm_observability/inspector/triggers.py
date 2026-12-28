import math
from typing import Any

from llm_observability.domain.events import AnomalyEvent, StreamContext, TokenMetrics


class EntropySpikeTrigger:
    name = "entropy_spike"

    def __init__(self, threshold: float = 1.5, min_token_index: int = 0) -> None:
        if not math.isfinite(threshold) or threshold < 0.0:
            raise ValueError("threshold must be a finite non-negative float")
        if min_token_index < 0:
            raise ValueError("min_token_index must be non-negative")
        self._threshold = threshold
        self._min_token_index = min_token_index

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def min_token_index(self) -> int:
        return self._min_token_index

    def evaluate(
        self,
        metrics: TokenMetrics,
        context: StreamContext,
    ) -> AnomalyEvent | None:
        if metrics.token_index < self._min_token_index:
            return None
        entropy = metrics.values.get("entropy")
        if entropy is None or entropy < self._threshold:
            return None
        payload: dict[str, Any] = {
            "token": metrics.token,
            "entropy": entropy,
            "threshold": self._threshold,
            "tags": dict(context.tags),
        }
        surprisal = metrics.values.get("surprisal")
        if surprisal is not None:
            payload["surprisal"] = surprisal
        top_k_mass = metrics.values.get("top_k_mass")
        if top_k_mass is not None:
            payload["top_k_mass"] = top_k_mass
        return AnomalyEvent(
            request_id=metrics.request_id,
            model=metrics.model,
            reason=self.name,
            score=entropy,
            token_index=metrics.token_index,
            timestamp_ns=metrics.timestamp_ns,
            payload=payload,
        )
