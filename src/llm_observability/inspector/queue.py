import asyncio
from typing import Protocol

from llm_observability.domain.events import AnomalyEvent, StreamContext, TokenMetrics


class AnomalyTrigger(Protocol):
    name: str

    def evaluate(
        self,
        metrics: TokenMetrics,
        context: StreamContext,
    ) -> AnomalyEvent | None: ...


class InspectionQueue(Protocol):
    @property
    def dropped_count(self) -> int: ...

    def qsize(self) -> int: ...

    def enqueue_nowait(self, event: AnomalyEvent) -> bool: ...


class InMemoryInspectionQueue:
    def __init__(self, maxsize: int = 1024) -> None:
        self._queue: asyncio.Queue[AnomalyEvent] = asyncio.Queue(maxsize=maxsize)
        self._dropped_count = 0

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def qsize(self) -> int:
        return self._queue.qsize()

    def enqueue_nowait(self, event: AnomalyEvent) -> bool:
        try:
            self._queue.put_nowait(event)
            return True
        except asyncio.QueueFull:
            self._dropped_count += 1
            return False

    async def get(self) -> AnomalyEvent:
        return await self._queue.get()

    def drain_nowait(self) -> list[AnomalyEvent]:
        events: list[AnomalyEvent] = []
        while True:
            try:
                events.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                return events
