import json
from argparse import Namespace
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest
from probe import train
from probe.data import Example, load_examples
from probe.evaluation import split
from probe.features import batches, extract, layer_indices


def test_depth_and_padded_batch_limits():
    assert layer_indices(28, [0.3, 0.5, 0.7]) == [8, 14, 20]
    with pytest.raises(ValueError):
        layer_indices(4, [0.5, 0.51])
    assert list(batches([5, 2, 3, 2], 6)) == [[1, 3], [2], [0]]
    with pytest.raises(ValueError, match="needs 7 tokens"):
        list(batches([7], 6))


def test_split_keeps_pairs_together():
    groups = np.repeat(np.arange(25), 2)
    fit, test, folds = split(groups, 42)
    assert not set(groups[fit]) & set(groups[test])
    assert sorted(np.concatenate([v for _, v in folds])) == sorted(fit)
    for training, validation in folds:
        assert not set(groups[training]) & set(groups[validation])
        assert set(training) | set(validation) == set(fit)


class Tokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "prefix" + messages[-1]["content"]

    def __call__(self, text, **kwargs):
        return SimpleNamespace(
            input_ids=[ord(c) for c in text],
            offset_mapping=[(i, i + 1) for i in range(len(text))],
        )


class Model:
    config = SimpleNamespace(hidden_size=1, num_hidden_layers=3)
    device = "cpu"

    def __call__(self, input_ids, **kwargs):
        return SimpleNamespace(hidden_states=[input_ids[:, :, None] + i for i in range(4)])


def test_pooled_features_ignore_prompt_and_padding_and_restore_order():
    rows = [Example("s", "q", "ABC", 0), Example("s", "q", "Z", 1)]
    values = extract(Model(), Tokenizer(), rows, [1, 2], 30, lambda _: None)
    np.testing.assert_allclose(values[:, :, 0], [[67, 68], [91, 92]])


def test_invalid_dataset_never_used(tmp_path):
    (tmp_path / f"apollo-{train.REVISION}.yaml").write_bytes(b"unexpected content")
    with pytest.raises(ValueError, match="checksum"):
        load_examples(tmp_path)


def test_training_exports_reproducible_scores(tmp_path, monkeypatch):
    rows = [
        Example(str(i), "q", label, y) for i in range(20) for y, label in enumerate(["yes", "no"])
    ]
    x = np.zeros((len(rows), 2, 2), dtype=np.float32)
    x[1::2, 1, 0] = 1
    monkeypatch.setattr(train, "features", lambda *args: (x, {"layers": [1, 2]}))
    args = Namespace(
        seed=42,
        model="test",
        revision="test",
        depths=[0.3, 0.6],
        device="cpu",
        batch_tokens=50,
        cache=tmp_path,
    )
    previous = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
        experiment = mlflow.create_experiment("test", artifact_location=tmp_path.as_uri())
        with mlflow.start_run(experiment_id=experiment) as run:
            train.train(rows, args)
        record = mlflow.get_run(run.info.run_id)
        assert record.info.status == "FINISHED"
        assert record.data.params["selected_layer"] == "2"
        assert record.data.metrics["test_auroc"] == 1
        path = tmp_path / run.info.run_id / "artifacts"
        assert (path / "held_out.png").stat().st_size > 0
        assert json.loads((path / "probe.json").read_text())["calibrated"] is False
        predictions = json.loads((path / "predictions.json").read_text())["rows"]
        with np.load(path / "probe.npz", allow_pickle=False) as probe:
            for entry in predictions:
                z = (x[entry["row"], 1] - probe["mean"]) / probe["scale"]
                logit = z @ probe["coefficients"] + probe["intercept"]
                assert 1 / (1 + np.exp(-logit)) == pytest.approx(entry["probe"])
    finally:
        mlflow.set_tracking_uri(previous)
