from typing import Protocol, runtime_checkable

from llm_observability.domain.events import (
    AnomalyEvent,
    MisalignmentResult,
    StreamSummary,
    TokenMetrics,
)


class TelemetrySink(Protocol):
    async def emit_token(self, metrics: TokenMetrics) -> None: ...

    async def emit_summary(self, summary: StreamSummary) -> None: ...

    async def close(self) -> None: ...


@runtime_checkable
class AnomalySink(Protocol):
    async def emit_anomaly(self, event: AnomalyEvent) -> None: ...


@runtime_checkable
class MisalignmentSink(Protocol):
    async def emit_misalignment(self, result: MisalignmentResult) -> None: ...
