from typing import Any

import orjson

from llm_observability.domain.events import (
    StreamContext,
    TokenEvent,
    TokenLogprob,
    TopLogprob,
)


class SSEDecoder:
    __slots__ = ("_buffer",)

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, chunk: bytes) -> list[bytes]:
        if not chunk:
            return []
        self._buffer.extend(chunk)
        payloads: list[bytes] = []
        while True:
            newline_idx = self._buffer.find(b"\n")
            if newline_idx == -1:
                break
            line = bytes(self._buffer[:newline_idx])
            del self._buffer[: newline_idx + 1]
            payload = self._parse_line(line)
            if payload is not None:
                payloads.append(payload)
        return payloads

    def flush(self) -> list[bytes]:
        if not self._buffer:
            return []
        line = bytes(self._buffer)
        self._buffer.clear()
        payload = self._parse_line(line)
        return [payload] if payload is not None else []

    @staticmethod
    def _parse_line(line: bytes) -> bytes | None:
        if line.endswith(b"\r"):
            line = line[:-1]
        if not line.startswith(b"data:"):
            return None
        data = line[5:]
        if data.startswith(b" "):
            data = data[1:]
        if not data or data == b"[DONE]":
            return None
        return data


def _parse_top_logprobs(raw: Any) -> tuple[TopLogprob, ...]:
    if not isinstance(raw, list):
        return ()
    parsed: list[TopLogprob] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        token = entry.get("token")
        logprob = entry.get("logprob")
        if not isinstance(token, str) or not isinstance(logprob, int | float):
            continue
        raw_id = entry.get("id")
        token_id = raw_id if isinstance(raw_id, int) else None
        parsed.append(TopLogprob(token=token, logprob=float(logprob), token_id=token_id))
    return tuple(parsed)


def extract_token_events(
    payload: bytes,
    context: StreamContext,
    timestamp_ns: int,
) -> list[TokenEvent]:
    try:
        data = orjson.loads(payload)
    except orjson.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return []
    choice = choices[0]
    if not isinstance(choice, dict):
        return []

    raw_model = data.get("model")
    model = raw_model if isinstance(raw_model, str) and raw_model else context.model
    raw_finish = choice.get("finish_reason")
    finish_reason = raw_finish if isinstance(raw_finish, str) else None

    logprobs = choice.get("logprobs")
    if isinstance(logprobs, dict):
        content_items = logprobs.get("content")
        if isinstance(content_items, list) and content_items:
            events: list[TokenEvent] = []
            for offset, item in enumerate(content_items):
                if not isinstance(item, dict):
                    continue
                token = item.get("token")
                logprob_val = item.get("logprob")
                if not isinstance(token, str) or not isinstance(logprob_val, int | float):
                    continue
                raw_id = item.get("id")
                token_id = raw_id if isinstance(raw_id, int) else None
                token_logprob = TokenLogprob(
                    token=token,
                    logprob=float(logprob_val),
                    top_logprobs=_parse_top_logprobs(item.get("top_logprobs")),
                    token_id=token_id,
                )
                events.append(
                    TokenEvent(
                        request_id=context.request_id,
                        model=model,
                        token_index=context.token_count + offset,
                        token=token,
                        timestamp_ns=timestamp_ns,
                        logprob=token_logprob,
                        finish_reason=finish_reason,
                    )
                )
            if events:
                return events

    token_text: str | None = None
    delta = choice.get("delta")
    if isinstance(delta, dict):
        raw_content = delta.get("content")
        if isinstance(raw_content, str) and raw_content:
            token_text = raw_content
        else:
            raw_reasoning = delta.get("reasoning_content")
            if isinstance(raw_reasoning, str) and raw_reasoning:
                token_text = raw_reasoning
            else:
                raw_vllm_reasoning = delta.get("reasoning")
                if isinstance(raw_vllm_reasoning, str) and raw_vllm_reasoning:
                    token_text = raw_vllm_reasoning
    else:
        raw_text = choice.get("text")
        if isinstance(raw_text, str) and raw_text:
            token_text = raw_text

    if token_text is None:
        return []

    return [
        TokenEvent(
            request_id=context.request_id,
            model=model,
            token_index=context.token_count,
            token=token_text,
            timestamp_ns=timestamp_ns,
            logprob=None,
            finish_reason=finish_reason,
        )
    ]
