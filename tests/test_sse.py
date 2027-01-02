import orjson

from llm_observability.domain.events import StreamContext
from llm_observability.proxy.sse import AnswerCapture, SSEDecoder, extract_token_events


def _context() -> StreamContext:
    return StreamContext(
        request_id="req-1",
        model="Qwen3.5-4B-Q4_K_M.gguf",
        endpoint="/v1/chat/completions",
        started_ns=1_000,
    )


def test_sse_decoder_handles_split_chunks_crlf_and_done() -> None:
    decoder = SSEDecoder()
    assert decoder.feed(b'data: {"a":') == []
    assert decoder.feed(b'1}\r\n\r\ndata: {"b":2}\ndata: [DONE]\n') == [
        b'{"a":1}',
        b'{"b":2}',
    ]
    assert decoder.flush() == []


def test_sse_decoder_flush_trailing_line() -> None:
    decoder = SSEDecoder()
    assert decoder.feed(b'data: {"tail":true}') == []
    assert decoder.flush() == [b'{"tail":true}']


def test_sse_decoder_preserves_combined_and_fragmented_events() -> None:
    decoder = SSEDecoder()
    assert decoder.feed(b"data: one\n\n") == [b"one"]
    assert decoder.feed(b"data:tw") == []
    assert decoder.feed(b"o\n\n") == [b"two"]
    assert decoder.feed(b"data: three\n\ndata: four\n\n") == [b"three", b"four"]
    assert not decoder.done
    assert decoder.feed(b"data: [DONE]\n\n") == []
    assert decoder.done


def test_extract_token_events_with_logprobs() -> None:
    payload = orjson.dumps(
        {
            "model": "Qwen3.5-4B-Q4_K_M.gguf",
            "choices": [
                {
                    "finish_reason": None,
                    "delta": {"content": "Hello"},
                    "logprobs": {
                        "content": [
                            {
                                "id": 9419,
                                "token": "Hello",
                                "logprob": -0.12,
                                "top_logprobs": [
                                    {"id": 9419, "token": "Hello", "logprob": -0.12},
                                    {"id": 12675, "token": "Hi", "logprob": -3.4},
                                ],
                            }
                        ]
                    },
                }
            ],
        }
    )
    events = extract_token_events(payload, _context(), timestamp_ns=2_000)
    assert len(events) == 1
    event = events[0]
    assert event.token == "Hello"
    assert event.token_index == 0
    assert event.logprob is not None
    assert event.logprob.token_id == 9419
    assert event.logprob.logprob == -0.12
    assert len(event.logprob.top_logprobs) == 2
    assert event.logprob.top_logprobs[1].token == "Hi"


def test_capture_falls_back_to_logprob_tokens_only_when_delta_is_absent() -> None:
    capture = AnswerCapture(32)
    logprobs = {"content": [{"token": "Hello", "logprob": -0.5}]}
    for choice in [
        {"logprobs": logprobs},
        {"delta": {"content": "!"}, "logprobs": logprobs},
        {"delta": {"content": ""}, "logprobs": logprobs},
    ]:
        extract_token_events(orjson.dumps({"choices": [choice]}), _context(), 0, capture)
    assert capture.answer() == "Hello!"


def test_extract_token_events_without_logprobs_and_reasoning() -> None:
    chat_payload = orjson.dumps(
        {"choices": [{"delta": {"reasoning_content": "step"}, "finish_reason": None}]}
    )
    events = extract_token_events(chat_payload, _context(), timestamp_ns=3_000)
    assert len(events) == 1
    assert events[0].token == "step"
    assert events[0].logprob is None

    vllm_reasoning_payload = orjson.dumps(
        {
            "model": "Nanbeige/Nanbeige4.3-3B-INT4",
            "choices": [{"delta": {"reasoning": "think"}, "finish_reason": None}],
        }
    )
    vllm_events = extract_token_events(vllm_reasoning_payload, _context(), timestamp_ns=3_500)
    assert len(vllm_events) == 1
    assert vllm_events[0].token == "think"
    assert vllm_events[0].model == "Nanbeige/Nanbeige4.3-3B-INT4"
    assert vllm_events[0].logprob is None

    completion_payload = orjson.dumps({"choices": [{"text": "world", "finish_reason": "stop"}]})
    comp_events = extract_token_events(completion_payload, _context(), timestamp_ns=4_000)
    assert len(comp_events) == 1
    assert comp_events[0].token == "world"
    assert comp_events[0].finish_reason == "stop"


def test_extract_token_events_ignores_malformed_and_role_only() -> None:
    assert extract_token_events(b"{bad json", _context(), timestamp_ns=2_000) == []
    role_only = orjson.dumps({"choices": [{"delta": {"role": "assistant", "content": None}}]})
    assert extract_token_events(role_only, _context(), timestamp_ns=2_000) == []
