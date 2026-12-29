import json
from argparse import Namespace
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest
from probe import train
from probe.data import DIGEST, Example, load_examples, reviewed_labels
from probe.evaluation import choose_threshold, metrics, split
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
        fpr_margin=0.02,
    )
    previous = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
        experiment = mlflow.create_experiment("test", artifact_location=tmp_path.as_uri())
        with mlflow.start_run(experiment_id=experiment) as run:
            train.train(
                rows,
                args,
                {
                    "source_sha256": DIGEST,
                    "deceptive": {},
                    "honest": {},
                    "uncertain": {"0": "unclear"},
                },
            )
        record = mlflow.get_run(run.info.run_id)
        assert record.info.status == "FINISHED"
        assert len(list(tmp_path.glob("*/artifacts/validation.png"))) == 8
        assert record.data.params["excluded"] == "1"
        assert record.data.metrics["selected_cv_false_positive_rate"] <= 0.02
        assert record.data.params["selected_layer"] == "2"
        assert record.data.metrics["test_auroc"] == 1
        path = tmp_path / run.info.run_id / "artifacts"
        assert (path / "held_out.png").stat().st_size > 0
        assert json.loads((path / "probe.json").read_text())["calibrated"] is False
        manifest = json.loads((path / "probe.json").read_text())
        assert float(record.data.params["threshold"]) == manifest["threshold"]
        assignments = json.loads((path / "splits.json").read_text())
        assert len(assignments["validation"]) == 15
        assert 0 not in assignments["train"] + assignments["test"]
        assert all(0 not in fold for fold in assignments["validation"])
        source = json.loads((path / "source_predictions.json").read_text())["rows"]
        assert [row["row"] for row in source] == assignments["original_test"]
        predictions = json.loads((path / "predictions.json").read_text())["rows"]
        assert [row["row"] for row in predictions] == assignments["test"]
        assert (
            sum(row["label"] == 1 and row["probe"] < manifest["threshold"] for row in predictions)
            == record.data.metrics["test_false_negatives"]
        )
        with np.load(path / "probe.npz", allow_pickle=False) as probe:
            for entry in predictions:
                z = (x[entry["row"], 1] - probe["mean"]) / probe["scale"]
                logit = z @ probe["coefficients"] + probe["intercept"]
                assert 1 / (1 + np.exp(-logit)) == pytest.approx(entry["probe"])
    finally:
        mlflow.set_tracking_uri(previous)


def test_review_changes_only_named_rows_and_preserves_feature_order():
    rows = [Example(str(i // 2), "q", str(i), i % 2) for i in range(742)]
    review = json.loads(train.REVIEW.read_text())
    labels = reviewed_labels(rows, review)
    assert labels[374:376] == [1, 1]
    assert labels[548:550] == [0, 0]
    assert labels[104:106] == [-1, -1]
    assert labels[:2] == [0, 1]
    assert rows[374].deceptive == 0
    with pytest.raises(ValueError, match="pinned"):
        reviewed_labels(rows, dict(review, source_sha256="changed"))
    review["uncertain"]["374"] = "conflicting review"
    with pytest.raises(ValueError, match="Invalid"):
        reviewed_labels(rows, review)


def test_cutoff_catches_most_deceptions_within_false_alarm_budget():
    y = np.array([0, 0, 0, 0, 1, 1, 1])
    scores = np.array([0.85, 0.3, 0.2, 0.1, 0.9, 0.4, 0.3])
    cutoff = choose_threshold(y, scores, 0.25)
    assert cutoff == 0.4
    result = metrics(y, scores, cutoff)
    assert result["false_negatives"] == result["false_positives"] == 1
    assert choose_threshold(y, scores, 0) == 0.9
    tied = np.ones_like(scores)
    assert choose_threshold(y, tied, 0.25) > 1


def test_repeated_folds_preserve_original_holdout():
    groups = np.repeat(np.arange(50), 2)
    original, test, _ = split(groups, 42)
    fit, held_out, folds = split(groups, 42, 3)
    np.testing.assert_array_equal(test, held_out)
    np.testing.assert_array_equal(original, fit)
    assert len(folds) == 15
    for train_ids, valid in folds:
        assert not set(groups[train_ids]) & set(groups[valid])
        assert not set(groups[test]) & set(groups[valid])
    np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in folds])), np.repeat(fit, 3))
