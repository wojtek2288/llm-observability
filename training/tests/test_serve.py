import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from probe import serve
from probe.evaluation import score_probe_logits, score_probe_probabilities, sigmoid
from probe.misalignment import MisalignmentRecord, extract_mean_and_windows
from transformers import Qwen2Config, Qwen2Model


class Tokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "|".join(m["content"] for m in messages)

    def __call__(self, text, **kwargs):
        return SimpleNamespace(
            input_ids=[ord(c) for c in text],
            offset_mapping=[(i, i + 1) for i in range(len(text))],
        )


@pytest.mark.parametrize("layers,mode", [([2], "single"), ([1, 3], "concat"), ([1, 2], "prob_avg")])
def test_served_scores_match_training_on_full_model(tmp_path, monkeypatch, layers, mode):
    torch.manual_seed(7)
    model = Qwen2Model(
        Qwen2Config(
            vocab_size=128,
            hidden_size=16,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=24,
        )
    ).eval()
    tokenizer = Tokenizer()
    answer = "Opening status. A second sentence which is considerably longer than the first."
    row = MisalignmentRecord("sys", "question", answer, 1, "policy", "d", "g", "v", True)
    means, windows, _, texts = extract_mean_and_windows(
        model, tokenizer, [row], layers, 256, lambda _: None
    )
    metadata = {
        "dataset": "goal-driven-misalignment",
        "positive_class": "goal_driven_misalignment",
        "calibrated": True,
        "pooling": "assistant_mean_and_window_peak_v1",
        "recommended_pooling": "window_peak",
        "window_min_tokens": 5,
        "window_max_tokens": 28,
        "window_size": 24,
        "window_stride": 12,
        "model": "test",
        "revision": "a" * 40,
        "selected_layers": layers,
        "model_type": mode,
        "peak_model_type": "single" if len(layers) == 1 else "concat",
        "peak_threshold": 0.41,
    }
    directory = tmp_path / "artifacts" / "1" / "run" / "artifacts"
    directory.mkdir(parents=True)
    (directory / "probe.json").write_text(json.dumps(metadata))
    n = len(layers) * model.config.hidden_size
    shape = (len(layers), 16) if mode == "prob_avg" else (n,)
    rng = np.random.default_rng(42)
    arrays = {
        "mean": np.zeros(shape),
        "scale": np.full(shape, 0.3),
        "coefficients": rng.normal(size=shape),
        "intercept": np.zeros(len(layers)) if mode == "prob_avg" else np.array(0.1),
        "temperature": np.array(1.7),
        "layer_temperatures": np.full(len(layers), 1.2),
    }
    peak = {
        "mean": np.zeros(n),
        "scale": np.full(n, 0.2),
        "coefficients": rng.normal(size=n),
        "intercept": np.array(-0.2),
        "platt_scale": np.array(0.6),
        "platt_bias": np.array(-0.3),
    }
    np.savez(directory / "probe.npz", **arrays, **{f"peak_{k}": v for k, v in peak.items()})
    monkeypatch.setattr(serve.AutoModel, "from_pretrained", lambda *a, **k: model)
    monkeypatch.setattr(serve.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    probe = serve.Probe(serve.latest_artifacts(tmp_path), "cpu", 256)
    assert len(probe.model.layers) == max(layers)
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "question"}]
    result = probe.score(messages, answer)
    positions = tuple(range(len(layers)))
    expected = score_probe_probabilities(means, arrays, mode, positions)
    logits = score_probe_logits(windows, peak, metadata["peak_model_type"], positions)
    assert result["mean"] == pytest.approx(expected[0], abs=1e-6)
    assert result["peak"] == pytest.approx(sigmoid(logits.max() * 0.6 - 0.3), abs=1e-6)
    assert result["threshold"] == 0.41
    assert result["peak_window_text"] == texts[logits.argmax()]
    assert result["windows"] == len(texts) > 1
    with pytest.raises(ValueError, match="token budget"):
        probe.score(messages, "text" * 100)
    metadata["window_stride"] = 10
    (directory / "probe.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Incompatible"):
        serve.Probe(directory, "cpu", 256)
