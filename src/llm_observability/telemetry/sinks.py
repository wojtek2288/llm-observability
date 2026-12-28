import logging
from dataclasses import asdict

import orjson

from llm_observability.domain.events import StreamSummary, TokenMetrics


class NoopSink:
    async def emit_token(self, metrics: TokenMetrics) -> None:
        return None

    async def emit_summary(self, summary: StreamSummary) -> None:
        return None

    async def close(self) -> None:
        return None


class InMemorySink:
    def __init__(self) -> None:
        self.token_metrics: list[TokenMetrics] = []
        self.summaries: list[StreamSummary] = []

    async def emit_token(self, metrics: TokenMetrics) -> None:
        self.token_metrics.append(metrics)

    async def emit_summary(self, summary: StreamSummary) -> None:
        self.summaries.append(summary)

    async def close(self) -> None:
        return None


class StructuredLogSink:
    def __init__(self, logger_name: str = "llm_observability.telemetry") -> None:
        self._logger = logging.getLogger(logger_name)

    async def emit_token(self, metrics: TokenMetrics) -> None:
        return None

    async def emit_summary(self, summary: StreamSummary) -> None:
        self._logger.info(orjson.dumps(asdict(summary)).decode("utf-8"))

    async def close(self) -> None:
        return None
