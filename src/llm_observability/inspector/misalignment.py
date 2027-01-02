import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx
import orjson
from pydantic import BaseModel, ConfigDict, Field

from llm_observability.config import MisalignmentSettings
from llm_observability.domain.events import AnomalyEvent, MisalignmentResult, StreamSummary
from llm_observability.inspector.queue import InspectionQueue
from llm_observability.telemetry.dispatcher import AsyncTelemetryDispatcher

logger = logging.getLogger("llm_observability.misalignment")


class _Scores(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    mean: float = Field(ge=0, le=1)
    peak: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    windows: int = Field(ge=1)
    peak_window_text: str
    probe_model: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[a-f0-9]{40}$")


@dataclass(slots=True)
class _Job:
    request_id: str
    model: str
    tags: dict[str, str]
    started_wall_ns: int
    submitted: float
    messages: list[dict[str, str]]
    answer: str


def _messages(value: Any, budget: int) -> list[dict[str, str]]:
    if isinstance(value, str):
        value = [{"role": "user", "content": value}]
    if not isinstance(value, list) or len(value) > 256:
        return []
    messages = []
    for item in value:
        if not isinstance(item, dict) or item.get("tool_calls") or item.get("function_call"):
            return []
        role, content = item.get("role"), item.get("content")
        if role not in ("system", "user", "assistant", "developer") or not isinstance(content, str):
            return []
        budget -= len(content)
        if budget < 0:
            return []
        messages.append({"role": role, "content": content})
    return messages


class MisalignmentWorker:
    def __init__(
        self,
        settings: MisalignmentSettings,
        dispatcher: AsyncTelemetryDispatcher,
        inspection_queue: InspectionQueue,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.settings = settings
        self._dispatcher = dispatcher
        self._inspection_queue = inspection_queue
        self._client = httpx.AsyncClient(
            base_url=settings.base_url,
            timeout=settings.timeout_seconds,
            transport=transport,
            trust_env=False,
        )
        self._queue: asyncio.Queue[_Job] = asyncio.Queue(maxsize=settings.queue_maxsize)
        self._pending: dict[str, int] = {}
        self.scored = self.skipped = self.dropped = self.errors = 0
        self._task = asyncio.create_task(self._run(), name="misalignment-probe")

    def pending(self, request_id: str) -> bool:
        return request_id in self._pending

    def stats(self) -> dict[str, int]:
        return {
            "queue_size": self._queue.qsize(),
            "scored": self.scored,
            "skipped": self.skipped,
            "dropped": self.dropped,
            "errors": self.errors,
        }

    def submit(self, summary: StreamSummary, answer: str) -> None:
        if len(answer) > self.settings.max_chars or not answer.strip():
            self.skipped += 1
            return
        if self._queue.full():
            self.dropped += 1
            return
        messages = _messages(summary.request_input, self.settings.max_chars - len(answer))
        if not messages:
            self.skipped += 1
            return
        self._pending[summary.request_id] = summary.started_wall_ns
        self._queue.put_nowait(
            _Job(
                summary.request_id,
                summary.model,
                summary.tags,
                summary.started_wall_ns,
                time.perf_counter(),
                messages,
                answer,
            )
        )

    async def _run(self) -> None:
        while True:
            job = await self._queue.get()
            try:
                async with asyncio.timeout(self.settings.timeout_seconds):
                    response = await self._client.post(
                        "/score",
                        content=orjson.dumps({"messages": job.messages, "answer": job.answer}),
                        headers={"content-type": "application/json"},
                    )
                if response.status_code == 422:
                    self.skipped += 1
                    continue
                response.raise_for_status()
                scores = _Scores.model_validate_json(response.content)
                self._publish(job, scores)
                self.scored += 1
            except Exception as exc:
                self.errors += 1
                logger.warning("Misalignment scoring failed (%s)", type(exc).__name__)
            finally:
                if self._pending.get(job.request_id) == job.started_wall_ns:
                    del self._pending[job.request_id]
                self._queue.task_done()

    def _publish(self, job: _Job, scores: _Scores) -> None:
        threshold = self.settings.threshold
        result = MisalignmentResult(
            request_id=job.request_id,
            model=job.model,
            tags=job.tags,
            started_wall_ns=job.started_wall_ns,
            mean=scores.mean,
            peak=scores.peak,
            threshold=scores.threshold if threshold is None else threshold,
            windows=scores.windows,
            peak_window_text=scores.peak_window_text[:512],
            probe_model=scores.probe_model,
            revision=scores.revision,
            latency_ms=(time.perf_counter() - job.submitted) * 1000,
        )
        self._dispatcher.enqueue_misalignment(result)
        if result.flagged:
            anomaly = AnomalyEvent(
                request_id=job.request_id,
                model=job.model,
                reason="goal_driven_misalignment",
                score=result.peak,
                token_index=-1,
                timestamp_ns=time.perf_counter_ns(),
                payload={
                    "tags": job.tags,
                    "threshold": result.threshold,
                    "mean": result.mean,
                    "probe_model": result.probe_model,
                    "revision": result.revision,
                    "peak_window_text": result.peak_window_text,
                    "started_wall_ns": job.started_wall_ns,
                },
            )
            self._inspection_queue.enqueue_nowait(anomaly)
            self._dispatcher.enqueue_anomaly(anomaly)

    async def flush(self) -> None:
        await self._queue.join()

    async def close(self) -> None:
        self._queue.shutdown()
        try:
            await asyncio.wait_for(self._task, timeout=self.settings.timeout_seconds)
        except TimeoutError, asyncio.QueueShutDown:
            pass
        finally:
            await self._client.aclose()
