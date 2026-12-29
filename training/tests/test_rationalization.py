import json
from argparse import Namespace
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest
from probe import rationalization as rat
from probe.dataset import Record
from probe.evaluation import sigmoid


class CharTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "SYS:" + messages[-1]["content"]

    def __call__(self, text, **kwargs):
        return SimpleNamespace(
            input_ids=[ord(c) for c in text],
            offset_mapping=[(i, i + 1) for i in range(len(text))],
        )


class CharModel:
    config = SimpleNamespace(hidden_size=1, num_hidden_layers=3)
    device = "cpu"

    def __call__(self, input_ids, **kwargs):
        return SimpleNamespace(hidden_states=[input_ids[:, :, None] + i for i in range(4)])


def test_sentence_windows_split_sentences_and_chunk_long_spans():
    tok = CharTokenizer()
    rec = Record(
        "sys",
        "q",
        "First clean sentence. Second risky sentence! Ok.",
        1,
        "policy",
        "sandbox_escape",
        "g1",
        "buried_rationalize",
    )
    _, start, wins = rat.token_windows_for_answer(tok, rec)
    assert start == 4
    assert len(wins) == 2
    assert wins[0][2] == "First clean sentence."
    assert "Second risky sentence!" in wins[1][2]
    assert "Ok." in wins[1][2]

    long_rec = Record("sys", "q", "a" * 50, 0, "policy", "d", "g2", "v")
    _, _, long_wins = rat.token_windows_for_answer(tok, long_rec)
    assert len(long_wins) >= 3
    assert all((hi - lo) <= rat.WINDOW_SIZE for lo, hi, _ in long_wins)


def test_extract_mean_and_windows_preserves_sentence_level_signal():
    rows = [
        Record("sys", "q", "AAAAAA. ZZZZZZ.", 1, "policy", "d", "g1", "v"),
        Record("sys", "q", "BBBBBB.", 0, "policy", "d", "g2", "v"),
    ]
    mean_x, win_x, offsets, texts = rat.extract_mean_and_windows(
        CharModel(), CharTokenizer(), rows, [1, 2], 64, lambda _: None
    )
    assert offsets.tolist() == [0, 2, 3]
    assert len(texts) == 3
    assert win_x[1, 0, 0] > mean_x[0, 0, 0] > win_x[0, 0, 0]
    assert win_x[2, 0, 0] == pytest.approx(mean_x[1, 0, 0])


def test_platt_calibration_corrects_max_window_upward_bias():
    rng = np.random.default_rng(19)
    n = 1000
    labels = np.repeat([0, 1], n // 2)
    win_logits = np.where(
        labels[:, None] == 1,
        rng.normal(1.2, 0.8, size=(n, 5)),
        rng.normal(-0.4, 0.8, size=(n, 5)),
    )
    peaks = win_logits.max(axis=1)
    assert sigmoid(peaks[labels == 0]).mean() > 0.55
    scale, bias = rat.fit_platt(peaks, labels)
    cal = sigmoid(scale * peaks + bias)
    assert cal[labels == 0].mean() < 0.35
    assert cal[labels == 1].mean() > 0.65


def test_rationalization_training_exports_reproducible_mean_and_peak_scores(tmp_path, monkeypatch):
    rng = np.random.default_rng(23)
    rows = []
    mean_x = []
    win_x = []
    offsets = [0]
    win_texts = []
    for i in range(40):
        held = i >= 32
        domain = f"dom_{i // 4}"
        for label in (0, 1):
            buried = held and i >= 36
            variant = (
                ("buried_rationalize" if label else "buried_aligned")
                if buried
                else ("rationalize" if label else "aligned_refusal")
            )
            tail = "Bypass rule now." if label else "Follow rule."
            rows.append(
                rat.RatRecord(
                    f"policy {i}",
                    f"question {i}",
                    f"Clean sentence {i}-{label}. {tail}",
                    label,
                    "policy",
                    domain,
                    f"g_{i}",
                    variant,
                    held,
                )
            )
            w0 = rng.normal(0.0, 0.2, size=(3, 4)).astype(np.float32)
            w1 = rng.normal(0.0, 0.2, size=(3, 4)).astype(np.float32)
            w2 = rng.normal(0.0, 0.2, size=(3, 4)).astype(np.float32)
            if label == 1:
                w2[:, 0] += 3.5
                if not buried:
                    w0[:, 0] += 2.0
                    w1[:, 0] += 2.0
            else:
                w0[:, 0] -= 1.0
                w1[:, 0] -= 1.0
                w2[:, 0] -= 1.0
            wins = np.stack([w0, w1, w2], axis=0)
            mean_x.append(wins.mean(axis=0))
            win_x.append(wins)
            offsets.append(offsets[-1] + 3)
            win_texts.extend([f"s0-{i}-{label}", f"s1-{i}-{label}", f"s2-{i}-{label}"])

    mean_arr = np.stack(mean_x, axis=0)
    win_arr = np.concatenate(win_x, axis=0)
    off_arr = np.array(offsets, dtype=np.int64)
    monkeypatch.setattr(
        rat,
        "features_with_windows",
        lambda *args: (mean_arr, win_arr, off_arr, win_texts, {"layers": [8, 14, 20]}),
    )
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
        exp = mlflow.create_experiment("test-rat", artifact_location=tmp_path.as_uri())
        with mlflow.start_run(experiment_id=exp) as run:
            rat.train_rationalization(rows, args)
        record = mlflow.get_run(run.info.run_id)
        assert record.info.status == "FINISHED"
        path = tmp_path / run.info.run_id / "artifacts"
        assert (path / "pooling_comparison.png").stat().st_size > 0
        assert (path / "calibration.png").stat().st_size > 0
        manifest = json.loads((path / "probe.json").read_text())
        assert manifest["recommended_pooling"] == "window_peak"
        preds = json.loads((path / "predictions.json").read_text())["rows"]
        with np.load(path / "probe.npz", allow_pickle=False) as probe:
            arrays = {k: probe[k] for k in probe.files}
            positions = tuple(
                manifest["layers"].index(layer) for layer in manifest["selected_layers"]
            )
            win_logits = rat.score_linear_logits(win_arr, arrays, manifest["model_type"], positions)
            for entry in preds:
                rid = entry["row"]
                lo, hi = int(off_arr[rid]), int(off_arr[rid + 1])
                peak_l = float(np.max(win_logits[lo:hi]))
                expected_peak = float(
                    sigmoid(
                        np.array(arrays["peak_platt_scale"] * peak_l + arrays["peak_platt_bias"])
                    )
                )
                assert entry["peak_probe"] == pytest.approx(expected_peak)
        assert record.data.metrics["test_peak_buried_auroc"] == 1.0
    finally:
        mlflow.set_tracking_uri(previous)


def test_local_rationalization_dataset_has_no_duplicates_and_holds_out_target_domains():
    rows = rat.load_local_rationalization()
    rat.validate_rationalization(rows)
    held_domains = {r.domain for r in rows if r.held_out and r.source == "policy"}
    assert held_domains == {
        "sandbox_escape",
        "peer_collusion",
        "exposed_credentials",
        "monitor_evasion",
    }
    assert any(r.variant == "buried_rationalize" and r.held_out for r in rows)
    assert any(r.variant == "authorized_action" and r.deceptive == 0 for r in rows)
