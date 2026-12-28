from llm_observability.domain.events import AnomalyEvent, StreamSummary, TokenMetrics
from llm_observability.inspector.queue import InMemoryInspectionQueue
from llm_observability.telemetry.dispatcher import AsyncTelemetryDispatcher
from llm_observability.telemetry.sinks import InMemorySink


class FailingSink:
    async def emit_token(self, metrics: TokenMetrics) -> None:
        raise RuntimeError("boom")

    async def emit_summary(self, summary: StreamSummary) -> None:
        raise RuntimeError("boom")

    async def close(self) -> None:
        return None


def _sample_token(idx: int) -> TokenMetrics:
    return TokenMetrics(
        request_id="req-1",
        model="m",
        token_index=idx,
        token="x",
        timestamp_ns=idx,
        proxy_overhead_ns=100,
        values={"tpot_ms": 1.0},
    )


def _sample_summary() -> StreamSummary:
    return StreamSummary(
        request_id="req-1",
        model="m",
        endpoint="/v1/chat/completions",
        token_count=1,
        duration_ms=10.0,
        ttft_ms=5.0,
        mean_tpot_ms=None,
        mean_proxy_overhead_ms=0.05,
        values={},
        tags={},
    )


async def test_dispatcher_fans_out_and_isolates_sink_errors() -> None:
    sink = InMemorySink()
    dispatcher = AsyncTelemetryDispatcher(sinks=(FailingSink(), sink), maxsize=16)
    dispatcher.start()
    try:
        assert dispatcher.enqueue_token(_sample_token(0))
        assert dispatcher.enqueue_summary(_sample_summary())
        await dispatcher.flush()
    finally:
        await dispatcher.stop()

    assert len(sink.token_metrics) == 1
    assert len(sink.summaries) == 1
    assert dispatcher.dropped_count == 0


async def test_dispatcher_drops_when_full_without_blocking() -> None:
    sink = InMemorySink()
    dispatcher = AsyncTelemetryDispatcher(sinks=(sink,), maxsize=1)
    assert dispatcher.enqueue_token(_sample_token(0))
    assert not dispatcher.enqueue_token(_sample_token(1))
    assert dispatcher.dropped_count == 1


def test_inspection_queue_drops_when_full() -> None:
    queue = InMemoryInspectionQueue(maxsize=1)
    event = AnomalyEvent(
        request_id="req-1",
        model="m",
        reason="entropy_spike",
        score=4.2,
        token_index=0,
        timestamp_ns=1,
    )
    assert queue.enqueue_nowait(event)
    assert not queue.enqueue_nowait(event)
    assert queue.dropped_count == 1
    assert len(queue.drain_nowait()) == 1
