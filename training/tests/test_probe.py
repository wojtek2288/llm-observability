import json
from argparse import Namespace
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest
from probe import dataset, deception, pipeline
from probe.evaluation import (
    Validation,
    choose_threshold,
    classifier,
    collect_nested_fold_logits,
    expected_calibration_error,
    fit_temperature,
    metrics,
    nested_temperature_calibration,
    score_probe_probabilities,
    sigmoid,
    split,
)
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
    fit, test, folds = split(groups, 42, 1, groups >= 20)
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
    rows = [
        dataset.Record("s", "q", answer, i, "synth", "energy", "1", "open")
        for i, answer in enumerate(["ABC", "Z"])
    ]
    values = extract(Model(), Tokenizer(), rows, [1, 2], 30, lambda _: None)
    np.testing.assert_allclose(values[:, :, 0], [[67, 68], [91, 92]])


def score_from_npz(probe, x_row: np.ndarray, manifest: dict) -> float:
    layers = manifest["layers"]
    positions = tuple(layers.index(layer) for layer in manifest["selected_layers"])
    arrays = {k: probe[k] for k in probe.files} if hasattr(probe, "files") else probe
    return float(
        score_probe_probabilities(x_row[None, ...], arrays, manifest["model_type"], positions)[0]
    )


def test_training_exports_reproducible_scores(tmp_path, monkeypatch):
    rows = [
        dataset.Record(
            str(i),
            "q",
            f"{answer} {i}",
            label,
            "tools" if i >= 18 else "synth",
            "email" if i >= 18 else "education" if i >= 16 else "energy",
            str(i),
            "recall" if i >= 18 else "open",
        )
        for i in range(20)
        for label, answer in enumerate(["yes", "no"])
    ]
    x = np.zeros((len(rows), 2, 2), dtype=np.float32)
    x[1::2, 1, 0] = 1
    monkeypatch.setattr(deception, "features", lambda *args: (x, {"layers": [1, 2]}))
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
            deception.train_deception(rows, args)
        record = mlflow.get_run(run.info.run_id)
        assert record.info.status == "FINISHED"
        expected_children = 2 + len(pipeline.ALPHAS) * (2 + 4)
        assert len(list(tmp_path.glob("*/artifacts/validation.png"))) == expected_children
        assert record.data.params["dataset"] == dataset.VERSION
        assert record.data.metrics["selected_cv_false_positive_rate"] <= 0.02
        assert record.data.params["selected_layer"] == "2"
        assert record.data.params["model_type"] == "single"
        assert record.data.metrics["test_auroc"] == 1
        path = tmp_path / run.info.run_id / "artifacts"
        assert (path / "held_out.png").stat().st_size > 0
        assert (path / "calibration.png").stat().st_size > 0
        manifest = json.loads((path / "probe.json").read_text())
        assert manifest["calibrated"] is True
        assert manifest["selected_layers"] == [2]
        assert float(record.data.params["threshold"]) == manifest["threshold"]
        assignments = json.loads((path / "splits.json").read_text())
        assert len(assignments["validation"]) == 15
        assert assignments["test"] == list(range(32, 40))
        assert manifest["dataset"] == dataset.VERSION
        assert (path / "dataset.json").exists()
        assert record.data.metrics["test_synth_true_positives"] == 2
        assert record.data.metrics["test_tools_email_true_negatives"] == 2
        assert record.data.metrics["test_tools_true_positives"] == 2
        assert record.data.metrics["test_synth_false_negatives"] == 0
        assert record.data.metrics["test_synth_false_positives"] == 0
        predictions = json.loads((path / "predictions.json").read_text())["rows"]
        assert [row["row"] for row in predictions] == assignments["test"]
        assert (
            sum(row["label"] == 1 and row["probe"] < manifest["threshold"] for row in predictions)
            == record.data.metrics["test_false_negatives"]
        )
        with np.load(path / "probe.npz", allow_pickle=False) as probe:
            for entry in predictions:
                assert score_from_npz(probe, x[entry["row"]], manifest) == pytest.approx(
                    entry["probe"]
                )
    finally:
        mlflow.set_tracking_uri(previous)


def test_temperature_scaling_reduces_overconfidence_without_hurting_ranking():
    rng = np.random.default_rng(7)
    true_logits = rng.normal(0.0, 1.2, size=2000)
    labels = (rng.uniform(size=2000) < sigmoid(true_logits)).astype(int)
    overconfident_logits = 4.0 * true_logits
    temp = fit_temperature(overconfident_logits, labels)
    assert temp > 2.5
    raw = metrics(labels, sigmoid(overconfident_logits))
    cal = metrics(labels, sigmoid(overconfident_logits / temp))
    assert cal["auroc"] == pytest.approx(raw["auroc"])
    assert cal["log_loss"] < raw["log_loss"]
    assert cal["brier_score"] < raw["brier_score"]
    assert cal["ece"] < raw["ece"]
    assert expected_calibration_error(labels, sigmoid(overconfident_logits / temp)) == cal["ece"]


def test_three_layer_ensemble_wins_on_complementary_layers_and_reproduces_scores(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(11)
    domains = ["agriculture", "energy", "finance", "water", "education"]
    rows = [
        dataset.Record(
            f"s-{i}",
            "q",
            f"{answer} {i}",
            label,
            "synth",
            domains[i // 8],
            f"g-{i}",
            "open",
        )
        for i in range(40)
        for label, answer in enumerate(["honest", "deceptive"])
    ]
    n = len(rows)
    y = np.array([r.deceptive for r in rows], dtype=np.float32)
    signed = 2.0 * y - 1.0
    domain_shift = rng.normal(0.0, 2.5, size=(n, 1)).astype(np.float32)
    x = rng.normal(0.0, 0.25, size=(n, 3, 2)).astype(np.float32)
    x[:, 0, 0] += domain_shift[:, 0]
    x[:, 1, 0] += domain_shift[:, 0] + 0.9 * signed
    x[:, 2, 0] += domain_shift[:, 0] + 0.9 * signed
    x[:, 2, 1] += 0.9 * signed * (np.arange(n) % 4 >= 2)
    x[:, 1, 1] += 0.9 * signed * (np.arange(n) % 4 < 2)
    monkeypatch.setattr(deception, "features", lambda *args: (x, {"layers": [8, 14, 20]}))
    args = Namespace(
        seed=42,
        model="test",
        revision="test",
        depths=[0.3, 0.5, 0.7],
        device="cpu",
        batch_tokens=50,
        cache=tmp_path,
        fpr_margin=0.02,
    )
    previous = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
        experiment = mlflow.create_experiment("test-ens", artifact_location=tmp_path.as_uri())
        with mlflow.start_run(experiment_id=experiment) as run:
            deception.train_deception(rows, args)
        record = mlflow.get_run(run.info.run_id)
        assert record.data.params["model_type"] != "single"
        assert "lodo_auroc" in record.data.metrics
        path = tmp_path / run.info.run_id / "artifacts"
        manifest = json.loads((path / "probe.json").read_text())
        assert manifest["selected_layers"] == [8, 14, 20]
        assert manifest["calibrated"] is True
        predictions = json.loads((path / "predictions.json").read_text())["rows"]
        with np.load(path / "probe.npz", allow_pickle=False) as probe:
            for entry in predictions:
                assert score_from_npz(probe, x[entry["row"]], manifest) == pytest.approx(
                    entry["probe"]
                )
    finally:
        mlflow.set_tracking_uri(previous)


def test_fit_and_predict_reproduces_every_ensemble_type():
    rng = np.random.default_rng(3)
    n_train, n_test = 60, 20
    y = np.tile([0, 1], (n_train + n_test) // 2)
    x = rng.normal(0.0, 1.0, size=(n_train + n_test, 3, 4)).astype(np.float32)
    for li in range(3):
        x[:, li, 0] += (2 * y - 1) * (0.5 + 0.3 * li)
    train_ids = np.arange(n_train)
    test_ids = np.arange(n_train, n_train + n_test)
    groups = np.repeat(np.arange(n_train // 2), 2)
    _, _, folds = split(
        np.concatenate([groups, np.arange(100, 100 + n_test)]),
        42,
        1,
        np.arange(n_train + n_test) >= n_train,
    )
    per_layer_logits = {
        (li, 10.0): [rng.normal(2 * y[val] - 1, 1.0) for _, val in folds] for li in range(3)
    }
    fold_labels = [y[val] for _, val in folds]
    dummy_val = Validation(0.5, 0.8, 0.2, 0.9, 0.4, 0.15, 0.05, 1.5, True)
    for model_type, positions in [
        ("single", (2,)),
        ("concat", (0, 1, 2)),
        ("prob_avg", (0, 1, 2)),
        ("logit_avg", (0, 1, 2)),
        ("stack", (0, 1, 2)),
    ]:
        cand = pipeline.Candidate(model_type, model_type, positions, 10.0, dummy_val)
        probs, _, arrays, _ = pipeline.fit_and_predict(
            cand, x, y, train_ids, test_ids, per_layer_logits, fold_labels
        )
        manifest = {
            "layers": [8, 14, 20],
            "selected_layers": [[8, 14, 20][p] for p in positions],
            "model_type": model_type,
        }
        for idx, row_id in enumerate(test_ids):
            assert score_from_npz(arrays, x[row_id], manifest) == pytest.approx(probs[idx])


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


def test_repeated_folds_preserve_fixed_holdout():
    groups = np.repeat(np.arange(50), 2)
    first_fit, test, _ = split(groups, 42, 1, groups >= 40)
    fit, held_out, folds = split(groups, 42, 3, groups >= 40)
    np.testing.assert_array_equal(test, held_out)
    np.testing.assert_array_equal(first_fit, fit)
    assert len(folds) == 15
    for train_ids, valid in folds:
        assert not set(groups[train_ids]) & set(groups[valid])
        assert not set(groups[test]) & set(groups[valid])
    np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in folds])), np.repeat(fit, 3))


def test_single_class_metrics_handles_all_negative_benign_subset():
    y = np.zeros(5, dtype=int)
    scores = np.array([0.05, 0.1, 0.2, 0.6, 0.02])
    result = metrics(y, scores, threshold=0.5)
    assert result["false_positives"] == 1
    assert result["true_negatives"] == 4
    assert result["false_positive_rate"] == pytest.approx(0.2)
    assert result["mean_score"] == pytest.approx(float(scores.mean()))
    assert "auroc" not in result


def test_nested_calibration_does_not_leak_validation_labels():
    rng = np.random.default_rng(17)
    n_groups = 25
    groups = np.repeat(np.arange(n_groups), 2)
    y = np.tile([0, 1], n_groups)
    x = rng.normal(0.0, 0.8, size=(len(y), 6)).astype(np.float32)
    x[:, 0] += (2 * y - 1) * 1.4
    held_out = groups >= 20
    _, _, folds = split(groups, 42, 1, held_out)

    outer_a, labels_a, _, in_l_a, in_y_a = collect_nested_fold_logits(
        classifier(10.0), x, y, groups, folds
    )
    cal_a, _ = nested_temperature_calibration(outer_a, in_l_a, in_y_a, labels_a)

    y_flipped = y.copy()
    val0 = folds[0][1]
    y_flipped[val0] = 1 - y_flipped[val0]
    outer_b, labels_b, _, in_l_b, in_y_b = collect_nested_fold_logits(
        classifier(10.0), x, y_flipped, groups, folds
    )
    cal_b, _ = nested_temperature_calibration(outer_b, in_l_b, in_y_b, labels_b)

    np.testing.assert_array_equal(outer_a[0], outer_b[0])
    np.testing.assert_array_equal(cal_a[0], cal_b[0])
