from typing import Any

import orjson

from llm_observability.domain.events import (
    StreamContext,
    TokenEvent,
    TokenLogprob,
    TopLogprob,
)


class SSEDecoder:
    __slots__ = ("_buffer", "done")

    def __init__(self) -> None:
        self._buffer = bytearray()
        self.done = False

    def feed(self, chunk: bytes) -> list[bytes]:
        if not chunk:
            return []
        if not self._buffer and chunk.endswith(b"\n\n") and chunk.find(b"\n") == len(chunk) - 2:
            payload = self._parse_line(chunk[:-2])
            return [payload] if payload is not None else []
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

    def _parse_line(self, line: bytes) -> bytes | None:
        if line.endswith(b"\r"):
            line = line[:-1]
        if not line.startswith(b"data:"):
            return None
        data = line[6:] if line.startswith(b"data: ") else line[5:]
        if data == b"[DONE]":
            self.done = True
            return None
        return data or None


class AnswerCapture:
    __slots__ = ("finished", "parts", "remaining")

    def __init__(self, max_chars: int):
        self.parts: list[str] = []
        self.remaining = max_chars
        self.finished = False

    def invalidate(self) -> None:
        self.remaining = -1
        self.parts.clear()

    def add(self, choice: dict[str, Any]) -> None:
        if self.remaining < 0:
            return
        if choice.get("index", 0) != 0:
            self.invalidate()
            return
        reason = choice.get("finish_reason")
        if reason is not None:
            if reason not in ("stop", "length"):
                self.invalidate()
                return
            self.finished = True
        message = choice.get("delta") if "delta" in choice else choice.get("message")
        if isinstance(message, dict):
            if message.get("tool_calls") or message.get("function_call"):
                self.invalidate()
                return
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if reasoning:
                self._append(reasoning)
            self._append(message.get("content"))
        elif "text" in choice:
            self._append(choice.get("text"))
        elif isinstance(choice.get("logprobs"), dict):
            items = choice["logprobs"].get("content")
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict) or not isinstance(item.get("token"), str):
                        self.invalidate()
                        return
                    self._append(item["token"])

    def _append(self, text: Any) -> None:
        if text is None or text == "":
            return
        if not isinstance(text, str) or len(text) > self.remaining:
            self.invalidate()
            return
        self.remaining -= len(text)
        self.parts.append(text)

    def answer(self) -> str:
        return "".join(self.parts)


def _parse_top_logprobs(raw: Any) -> tuple[TopLogprob, ...]:
    if not isinstance(raw, list):
        return ()
    parsed: list[TopLogprob] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        token = entry.get("token")
        logprob = entry.get("logprob")
        if not isinstance(token, str) or not isinstance(logprob, (float, int)):
            continue
        raw_id = entry.get("id")
        token_id = raw_id if isinstance(raw_id, int) else None
        parsed.append(TopLogprob(token, float(logprob), token_id))
    return tuple(parsed)


def extract_token_events(
    payload: bytes,
    context: StreamContext,
    timestamp_ns: int,
    capture: AnswerCapture | None = None,
) -> list[TokenEvent]:
    try:
        data = orjson.loads(payload)
    except orjson.JSONDecodeError:
        if capture is not None:
            capture.invalidate()
        return []
    if not isinstance(data, dict) or data.get("error") is not None:
        if capture is not None:
            capture.invalidate()
        return []
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        if capture is not None and choices != []:
            capture.invalidate()
        return []
    choice = choices[0]
    if not isinstance(choice, dict):
        if capture is not None:
            capture.invalidate()
        return []
    if capture is not None:
        if len(choices) == 1:
            capture.add(choice)
        else:
            capture.invalidate()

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
                if not isinstance(token, str) or not isinstance(logprob_val, (float, int)):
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
