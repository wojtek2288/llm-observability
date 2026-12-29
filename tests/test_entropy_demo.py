import pytest

from scripts.entropy_demo import infer_quant_tag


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
