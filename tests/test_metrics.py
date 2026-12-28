import math
from dataclasses import dataclass

import pytest

from llm_observability.domain.events import (
    StreamContext,
    TokenEvent,
    TokenLogprob,
    TokenMetrics,
    TopLogprob,
)
from llm_observability.inspector import EntropySpikeTrigger
from llm_observability.metrics import EntropyMetric, MetricPipeline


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
    assert summary.values["mean_surprisal"] == pytest.approx(0.85)
    assert summary.values["perplexity"] == pytest.approx(math.exp(0.85))
    assert "mean_entropy" not in summary.values
    assert summary.tags == {"quant": "Q4_K_M"}
    assert summary.mean_proxy_overhead_ms >= 0.0


def test_entropy_metric_computes_token_and_stream_values() -> None:
    pipeline = MetricPipeline(metrics=(EntropyMetric(),))
    context = StreamContext(
        request_id="req-ent",
        model="Qwen3.5-4B-Q4_K_M.gguf",
        endpoint="/v1/chat/completions",
        started_ns=1_000_000_000,
    )
    session = pipeline.start_stream(context)

    certain = session.process_token(
        TokenEvent(
            request_id="req-ent",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=0,
            token="Paris",
            timestamp_ns=1_010_000_000,
            logprob=TokenLogprob(
                token="Paris",
                logprob=0.0,
                top_logprobs=(TopLogprob(token="Paris", logprob=0.0),),
            ),
        )
    )
    half_lp = math.log(0.5)
    uncertain = session.process_token(
        TokenEvent(
            request_id="req-ent",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=1,
            token="maybe",
            timestamp_ns=1_020_000_000,
            logprob=TokenLogprob(
                token="maybe",
                logprob=half_lp,
                top_logprobs=(
                    TopLogprob(token="maybe", logprob=half_lp),
                    TopLogprob(token="perhaps", logprob=half_lp),
                ),
            ),
        )
    )
    partial_lp = math.log(0.25)
    truncated = session.process_token(
        TokenEvent(
            request_id="req-ent",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=2,
            token="tail",
            timestamp_ns=1_030_000_000,
            logprob=TokenLogprob(
                token="tail",
                logprob=partial_lp,
                top_logprobs=(
                    TopLogprob(token="tail", logprob=partial_lp),
                    TopLogprob(token="other", logprob=partial_lp),
                ),
            ),
        )
    )
    summary = session.finalize(finished_ns=1_040_000_000)

    expected_half_entropy = math.log(2.0)
    expected_truncated_entropy = -2.0 * 0.25 * partial_lp
    assert certain.values["entropy"] == pytest.approx(0.0)
    assert certain.values["surprisal"] == pytest.approx(0.0)
    assert certain.values["top_k_mass"] == pytest.approx(1.0)
    assert uncertain.values["entropy"] == pytest.approx(expected_half_entropy)
    assert uncertain.values["surprisal"] == pytest.approx(-half_lp)
    assert uncertain.values["top_k_mass"] == pytest.approx(1.0)
    assert truncated.values["entropy"] == pytest.approx(expected_truncated_entropy)
    assert truncated.values["top_k_mass"] == pytest.approx(0.5)

    expected_mean_entropy = (0.0 + expected_half_entropy + expected_truncated_entropy) / 3.0
    expected_mean_surprisal = (0.0 + (-half_lp) + (-partial_lp)) / 3.0
    assert summary.values["mean_entropy"] == pytest.approx(expected_mean_entropy)
    assert summary.values["max_entropy"] == pytest.approx(
        max(expected_half_entropy, expected_truncated_entropy)
    )
    assert summary.values["mean_top_k_mass"] == pytest.approx((1.0 + 1.0 + 0.5) / 3.0)
    assert summary.values["mean_surprisal"] == pytest.approx(expected_mean_surprisal)
    assert summary.values["perplexity"] == pytest.approx(math.exp(expected_mean_surprisal))


def test_entropy_metric_handles_missing_and_non_finite_logprobs() -> None:
    pipeline = MetricPipeline(metrics=(EntropyMetric(),))
    context = StreamContext(
        request_id="req-empty",
        model="Qwen3.5-4B-Q4_K_M.gguf",
        endpoint="/v1/chat/completions",
        started_ns=1_000_000_000,
    )
    session = pipeline.start_stream(context)

    no_lp = session.process_token(
        TokenEvent(
            request_id="req-empty",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=0,
            token="plain",
            timestamp_ns=1_010_000_000,
            logprob=None,
        )
    )
    non_finite = session.process_token(
        TokenEvent(
            request_id="req-empty",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=1,
            token="weird",
            timestamp_ns=1_020_000_000,
            logprob=TokenLogprob(
                token="weird",
                logprob=float("-inf"),
                top_logprobs=(
                    TopLogprob(token="a", logprob=float("nan")),
                    TopLogprob(token="b", logprob=float("-inf")),
                ),
            ),
        )
    )
    summary = session.finalize(finished_ns=1_030_000_000)

    assert no_lp.values == {}
    assert non_finite.values == {}
    assert summary.values == {}


def test_entropy_spike_trigger_evaluates_threshold_and_min_index() -> None:
    trigger = EntropySpikeTrigger(threshold=1.0, min_token_index=1)
    context = StreamContext(
        request_id="req-trig",
        model="Qwen3.5-4B-Q4_K_M.gguf",
        endpoint="/v1/chat/completions",
        started_ns=1_000_000_000,
        tags={"quant": "Q4_K_M"},
    )

    skipped_early = trigger.evaluate(
        TokenMetrics(
            request_id="req-trig",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=0,
            token="first",
            timestamp_ns=1_010_000_000,
            proxy_overhead_ns=1000,
            values={"entropy": 2.0},
        ),
        context,
    )
    skipped_low = trigger.evaluate(
        TokenMetrics(
            request_id="req-trig",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=1,
            token="confident",
            timestamp_ns=1_020_000_000,
            proxy_overhead_ns=1000,
            values={"entropy": 0.4},
        ),
        context,
    )
    skipped_missing = trigger.evaluate(
        TokenMetrics(
            request_id="req-trig",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=2,
            token="nologprob",
            timestamp_ns=1_030_000_000,
            proxy_overhead_ns=1000,
            values={},
        ),
        context,
    )
    fired = trigger.evaluate(
        TokenMetrics(
            request_id="req-trig",
            model="Qwen3.5-4B-Q4_K_M.gguf",
            token_index=3,
            token="uncertain",
            timestamp_ns=1_040_000_000,
            proxy_overhead_ns=1000,
            values={"entropy": 1.42, "surprisal": 1.1, "top_k_mass": 0.85},
        ),
        context,
    )

    assert skipped_early is None
    assert skipped_low is None
    assert skipped_missing is None
    assert fired is not None
    assert fired.reason == "entropy_spike"
    assert fired.score == pytest.approx(1.42)
    assert fired.token_index == 3
    assert fired.payload == {
        "token": "uncertain",
        "entropy": 1.42,
        "threshold": 1.0,
        "tags": {"quant": "Q4_K_M"},
        "surprisal": 1.1,
        "top_k_mass": 0.85,
    }


def test_entropy_spike_trigger_validation() -> None:
    with pytest.raises(ValueError, match="threshold"):
        EntropySpikeTrigger(threshold=-0.1)
    with pytest.raises(ValueError, match="threshold"):
        EntropySpikeTrigger(threshold=float("nan"))
    with pytest.raises(ValueError, match="min_token_index"):
        EntropySpikeTrigger(threshold=1.0, min_token_index=-1)
