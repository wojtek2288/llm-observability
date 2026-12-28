from dataclasses import dataclass

from llm_observability.domain.events import StreamContext, TokenEvent

NS_PER_MS = 1_000_000.0
NS_PER_SEC = 1_000_000_000.0


@dataclass(slots=True)
class LatencyState:
    prev_token_ns: int | None = None
    tpot_sum_ns: int = 0
    tpot_count: int = 0
    ttft_ms: float | None = None


class LatencyMetric:
    name = "latency"

    def create_state(self) -> LatencyState:
        return LatencyState()

    def on_token(
        self,
        event: TokenEvent,
        context: StreamContext,
        state: LatencyState,
    ) -> dict[str, float]:
        values: dict[str, float] = {}
        if state.prev_token_ns is None:
            ttft_ms = (event.timestamp_ns - context.started_ns) / NS_PER_MS
            state.ttft_ms = ttft_ms
            values["ttft_ms"] = ttft_ms
        else:
            delta_ns = event.timestamp_ns - state.prev_token_ns
            state.tpot_sum_ns += delta_ns
            state.tpot_count += 1
            values["tpot_ms"] = delta_ns / NS_PER_MS
        state.prev_token_ns = event.timestamp_ns
        return values

    def finalize(
        self,
        context: StreamContext,
        state: LatencyState,
    ) -> dict[str, float]:
        values: dict[str, float] = {}
        if state.ttft_ms is not None:
            values["ttft_ms"] = state.ttft_ms
        if state.tpot_count > 0:
            mean_tpot_ms = (state.tpot_sum_ns / state.tpot_count) / NS_PER_MS
            values["mean_tpot_ms"] = mean_tpot_ms
        if context.token_count > 0 and context.last_token_ns is not None:
            elapsed_s = (context.last_token_ns - context.started_ns) / NS_PER_SEC
            if elapsed_s > 0.0:
                values["tokens_per_second"] = context.token_count / elapsed_s
        return values
