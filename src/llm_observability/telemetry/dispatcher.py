import asyncio
import logging
from collections.abc import Iterable

from llm_observability.domain.events import (
    AnomalyEvent,
    MisalignmentResult,
    StreamSummary,
    TokenMetrics,
)
from llm_observability.telemetry.protocol import AnomalySink, MisalignmentSink, TelemetrySink

logger = logging.getLogger("llm_observability.dispatcher")

type TelemetryItem = TokenMetrics | StreamSummary | AnomalyEvent | MisalignmentResult | None


class AsyncTelemetryDispatcher:
    def __init__(
        self,
        sinks: Iterable[TelemetrySink] = (),
        maxsize: int = 8192,
    ) -> None:
        self._sinks: tuple[TelemetrySink, ...] = tuple(sinks)
        self._anomaly_sinks: tuple[AnomalySink, ...] = tuple(
            sink for sink in self._sinks if isinstance(sink, AnomalySink)
        )
        self._misalignment_sinks = tuple(
            sink for sink in self._sinks if isinstance(sink, MisalignmentSink)
        )
        self._queue: asyncio.Queue[TelemetryItem] = asyncio.Queue(maxsize=maxsize)
        self._task: asyncio.Task[None] | None = None
        self._dropped_count = 0

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    @property
    def sinks(self) -> tuple[TelemetrySink, ...]:
        return self._sinks

    def qsize(self) -> int:
        return self._queue.qsize()

    def start(self) -> None:
        if self._task is None and self._sinks:
            self._task = asyncio.create_task(self._worker(), name="telemetry-dispatcher")

    def enqueue_token(self, metrics: TokenMetrics) -> bool:
        if not self._sinks:
            return True
        return self._enqueue(metrics)

    def enqueue_summary(self, summary: StreamSummary) -> bool:
        if not self._sinks:
            return True
        return self._enqueue(summary)

    def enqueue_anomaly(self, event: AnomalyEvent) -> bool:
        if not self._anomaly_sinks:
            return True
        return self._enqueue(event)

    def enqueue_misalignment(self, result: MisalignmentResult) -> bool:
        return not self._misalignment_sinks or self._enqueue(result)

    def _enqueue(self, item: TelemetryItem) -> bool:
        try:
            self._queue.put_nowait(item)
            return True
        except asyncio.QueueFull:
            self._dropped_count += 1
            return False

    async def flush(self) -> None:
        if self._task is not None:
            await self._queue.join()

    async def stop(self) -> None:
        if self._task is not None:
            await self._queue.put(None)
            await self._task
            self._task = None
        for sink in self._sinks:
            try:
                await sink.close()
            except Exception:
                logger.exception("Error closing telemetry sink %s", type(sink).__name__)

    async def _worker(self) -> None:
        while True:
            item = await self._queue.get()
            try:
                if item is None:
                    return
                if isinstance(item, TokenMetrics):
                    for sink in self._sinks:
                        try:
                            await sink.emit_token(item)
                        except Exception:
                            logger.exception(
                                "Error emitting token metrics to %s",
                                type(sink).__name__,
                            )
                elif isinstance(item, StreamSummary):
                    for sink in self._sinks:
                        try:
                            await sink.emit_summary(item)
                        except Exception:
                            logger.exception(
                                "Error emitting stream summary to %s",
                                type(sink).__name__,
                            )
                elif isinstance(item, MisalignmentResult):
                    for probe_sink in self._misalignment_sinks:
                        try:
                            await probe_sink.emit_misalignment(item)
                        except Exception:
                            logger.exception(
                                "Error emitting misalignment score to %s", type(probe_sink).__name__
                            )
                else:
                    for anomaly_sink in self._anomaly_sinks:
                        try:
                            await anomaly_sink.emit_anomaly(item)
                        except Exception:
                            logger.exception(
                                "Error emitting anomaly event to %s",
                                type(anomaly_sink).__name__,
                            )
            finally:
                self._queue.task_done()
