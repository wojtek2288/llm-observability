from typing import Protocol

from llm_observability.domain.events import StreamSummary, TokenMetrics


class TelemetrySink(Protocol):
    async def emit_token(self, metrics: TokenMetrics) -> None: ...

    async def emit_summary(self, summary: StreamSummary) -> None: ...

    async def close(self) -> None: ...
