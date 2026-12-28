from dataclasses import dataclass

from llm_observability.domain.events import StreamContext, TokenEvent, TokenLogprob
from llm_observability.metrics.pipeline import MetricPipeline


@dataclass(slots=True)
class RunningMinLogprobState:
    min_logprob: float = 0.0
    seen: int = 0


class MinLogprobMetric:
    name = "min_logprob"

    def create_state(self) -> RunningMinLogprobState:
        return RunningMinLogprobState()

    def on_token(
        self,
        event: TokenEvent,
        context: StreamContext,
        state: RunningMinLogprobState,
    ) -> dict[str, float]:
        if event.logprob is None:
            return {}
        val = event.logprob.logprob
        state.min_logprob = val if state.seen == 0 else min(state.min_logprob, val)
        state.seen += 1
        return {"logprob": val}

    def finalize(
        self,
        context: StreamContext,
        state: RunningMinLogprobState,
    ) -> dict[str, float]:
        if state.seen == 0:
            return {}
        return {"min_logprob": state.min_logprob}


def test_metric_pipeline_latency_and_custom_plugin() -> None:
    pipeline = MetricPipeline.default().with_metric(MinLogprobMetric())
    context = StreamContext(
        request_id="req-1",
        model="Qwen3.5-4B-Q4_K_M.gguf",
        endpoint="/v1/chat/completions",
        started_ns=1_000_000_000,
        tags={"quant": "Q4_K_M"},
    )
    session = pipeline.start_stream(context)

    first = session.process_token(
        TokenEvent(
            request_id="req-1",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=0,
            token="Hello",
            timestamp_ns=1_050_000_000,
            logprob=TokenLogprob(token="Hello", logprob=-0.2),
        ),
        parse_overhead_ns=10_000,
    )
    second = session.process_token(
        TokenEvent(
            request_id="req-1",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=1,
            token=" world",
            timestamp_ns=1_060_000_000,
            logprob=TokenLogprob(token=" world", logprob=-1.5),
        ),
        parse_overhead_ns=10_000,
    )
    summary = session.finalize(finished_ns=1_070_000_000)

    assert first.values["ttft_ms"] == 50.0
    assert first.values["logprob"] == -0.2
    assert second.values["tpot_ms"] == 10.0
    assert second.values["logprob"] == -1.5
    assert summary.token_count == 2
    assert summary.ttft_ms == 50.0
    assert summary.mean_tpot_ms == 10.0
    assert summary.duration_ms == 70.0
    assert summary.values["min_logprob"] == -1.5
    assert summary.tags == {"quant": "Q4_K_M"}
    assert summary.mean_proxy_overhead_ms >= 0.0
