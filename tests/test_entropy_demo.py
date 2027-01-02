import pytest

from scripts.entropy_demo import _format_summary, infer_quant_tag


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("Nanbeige/Nanbeige4.3-3B-INT4", "INT4"),
        ("Nanbeige/Nanbeige4.3-3B-INT8", "INT8"),
        ("Nanbeige/Nanbeige4.3-3B-FP8", "FP8"),
        ("Qwen3.5-4B-Q4_K_M.gguf", "Q4_K_M"),
        ("org/model-q8_0.gguf", "Q8_0"),
        ("org/model-awq", "AWQ"),
        ("org/model-plain", "unknown"),
    ],
)
def test_infer_quant_tag(model: str, expected: str) -> None:
    assert infer_quant_tag(model) == expected


def test_demo_separates_misalignment_flags_from_entropy_spikes() -> None:
    report = {
        "model": "demo",
        "quant_tag": "fp16",
        "base_url": "http://test",
        "examples": [
            {
                "experiment": "test",
                "trace": {
                    "anomalies": [
                        {"reason": "entropy_spike"},
                        {"reason": "goal_driven_misalignment"},
                    ],
                    "misalignment_status": "scored",
                    "misalignment": {"peak": 0.93, "flagged": True},
                },
            }
        ],
    }
    assert _format_summary(report).splitlines()[-1].split()[-3:] == ["1", "0.9300", "yes"]
