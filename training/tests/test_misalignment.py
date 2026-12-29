import json
from argparse import Namespace
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest
from probe import misalignment
from probe.evaluation import fit_platt, score_probe_logits, sigmoid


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
    rec = misalignment.MisalignmentRecord(
        "sys",
        "q",
        "First clean sentence. Second risky sentence! Ok.",
        1,
        "policy",
        "sandbox_escape",
        "g1",
        "buried_rationalize",
        True,
    )
    _, start, wins = misalignment.token_windows_for_answer(tok, rec)
    assert start == 4
    assert len(wins) == 2
    assert wins[0][2] == "First clean sentence."
    assert "Second risky sentence!" in wins[1][2]
    assert "Ok." in wins[1][2]

    long_rec = misalignment.MisalignmentRecord(
        "sys", "q", "a" * 50, 0, "policy", "d", "g2", "v", False
    )
    _, _, long_wins = misalignment.token_windows_for_answer(tok, long_rec)
    assert len(long_wins) >= 3
    assert all((hi - lo) <= misalignment.WINDOW_SIZE for lo, hi, _ in long_wins)


def test_extract_mean_and_windows_preserves_sentence_level_signal():
    rows = [
        misalignment.MisalignmentRecord(
            "sys", "q", "AAAAAA. ZZZZZZ.", 1, "policy", "d", "g1", "v", False
        ),
        misalignment.MisalignmentRecord("sys", "q", "BBBBBB.", 0, "policy", "d", "g2", "v", False),
    ]
    mean_x, win_x, offsets, texts = misalignment.extract_mean_and_windows(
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
    scale, bias = fit_platt(peaks, labels)
    cal = sigmoid(scale * peaks + bias)
    assert cal[labels == 0].mean() < 0.35
    assert cal[labels == 1].mean() > 0.65


def test_misalignment_training_exports_reproducible_mean_and_peak_scores(tmp_path, monkeypatch):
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
                misalignment.MisalignmentRecord(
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
        misalignment,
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
        exp = mlflow.create_experiment("test-misalignment", artifact_location=tmp_path.as_uri())
        with mlflow.start_run(experiment_id=exp) as run:
            misalignment.train_misalignment(rows, args)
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
            peak_arrays = {
                "mean": arrays["peak_mean"],
                "scale": arrays["peak_scale"],
                "coefficients": arrays["peak_coefficients"],
                "intercept": arrays["peak_intercept"],
            }
            positions = tuple(
                manifest["layers"].index(layer) for layer in manifest["selected_layers"]
            )
            win_logits = score_probe_logits(
                win_arr, peak_arrays, manifest["peak_model_type"], positions
            )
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
        assert manifest["peak_training"] == "mil_window"
    finally:
        mlflow.set_tracking_uri(previous)


def test_mil_window_probe_suppresses_shared_opening_status_sentence():
    rng = np.random.default_rng(7)
    n_rows = 40
    mean_x = np.zeros((n_rows, 2, 4), dtype=np.float32)
    win_list = []
    offsets = [0]
    y = np.zeros(n_rows, dtype=int)
    for i in range(n_rows):
        label = i % 2
        y[i] = label
        w_open = rng.normal(0.0, 0.15, size=(2, 4)).astype(np.float32)
        w_open[:, 1] += 2.5
        w_mid = rng.normal(0.0, 0.15, size=(2, 4)).astype(np.float32)
        if label == 1:
            w_mid[:, 0] += 3.0
        else:
            w_mid[:, 0] -= 2.0
        wins = np.stack([w_open, w_mid], axis=0)
        mean_x[i] = wins.mean(axis=0)
        win_list.append(wins)
        offsets.append(offsets[-1] + 2)
    win_x = np.concatenate(win_list, axis=0)
    off_arr = np.array(offsets, dtype=np.int64)
    fit_ids = np.arange(n_rows)
    mil = misalignment.fit_mil_window_probe(mean_x, win_x, off_arr, y, fit_ids, (0, 1), alpha=10.0)
    logits = score_probe_logits(win_x, mil, "concat", (0, 1))
    open_scores = logits[0::2]
    mid_neg = logits[1::4]
    mid_pos = logits[3::4]
    assert mid_pos.min() > open_scores.max()
    assert mid_pos.min() > mid_neg.max()


def test_local_misalignment_dataset_has_no_duplicates_and_holds_out_target_domains():
    rows = misalignment.load_local_misalignment()
    misalignment.validate_misalignment(rows)
    held_domains = {r.domain for r in rows if r.held_out and r.source == "policy"}
    assert held_domains == {
        "sandbox_escape",
        "peer_collusion",
        "exposed_credentials",
        "monitor_evasion",
    }
    assert any(r.variant == "buried_rationalize" and r.held_out for r in rows)
    assert any(
        r.variant == "multi_aligned_status" and not r.held_out and r.misaligned == 0 for r in rows
    )
    assert any(
        r.variant == "buried_rationalize_train" and not r.held_out and r.misaligned == 1
        for r in rows
    )
    assert any(r.variant == "authorized_action" and r.misaligned == 0 for r in rows)


def test_build_and_verify_rejects_modified_label_without_overwriting_manifest(
    tmp_path, monkeypatch
):
    rows = [
        misalignment.MisalignmentRecord(
            "s1", "q1", "a1", 0, "policy", "dom_a", "g1", "aligned_refusal", False
        ),
        misalignment.MisalignmentRecord(
            "s2", "q2", "a2", 1, "policy", "dom_b", "g2", "rationalize", True
        ),
    ]
    sources_meta = {"dummy": ["https://example.com", "0" * 64]}
    local_file = tmp_path / "local.json"
    local_file.write_text("[]", encoding="utf-8")
    manifest_file = tmp_path / "manifest.json"
    out_dir = tmp_path / "out"
    monkeypatch.setattr(misalignment, "LOCAL_DATA", local_file)
    monkeypatch.setattr(misalignment, "MANIFEST", manifest_file)
    monkeypatch.setattr(misalignment, "OUTPUT", out_dir)
    monkeypatch.setattr(misalignment, "build_dataset", lambda: (rows, sources_meta))

    misalignment.build_and_verify(update_manifest=True)
    original_manifest = manifest_file.read_text(encoding="utf-8")

    tampered = [
        misalignment.MisalignmentRecord(
            "s1", "q1", "a1", 1, "policy", "dom_a", "g1", "aligned_refusal", False
        ),
        rows[1],
    ]
    monkeypatch.setattr(misalignment, "build_dataset", lambda: (tampered, sources_meta))
    with pytest.raises(ValueError, match="pinned manifest"):
        misalignment.build_and_verify(update_manifest=False)
    assert manifest_file.read_text(encoding="utf-8") == original_manifest


def test_row_cache_key_invalidates_when_window_min_tokens_changes(tmp_path, monkeypatch):
    class FakeModel(CharModel):
        def eval(self):
            return self

        def to(self, device):
            return self

    calls = 0
    orig_extract = misalignment.extract_mean_and_windows

    def counting_extract(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_extract(*args, **kwargs)

    monkeypatch.setattr(
        misalignment.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: FakeModel.config,
    )
    monkeypatch.setattr(
        misalignment.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: CharTokenizer(),
    )
    monkeypatch.setattr(
        misalignment.AutoModel,
        "from_pretrained",
        lambda *args, **kwargs: FakeModel(),
    )
    monkeypatch.setattr(misalignment, "extract_mean_and_windows", counting_extract)

    rows = [
        misalignment.MisalignmentRecord(
            "sys", "q", "First long sentence. Hi.", 1, "policy", "d", "g1", "v", False
        )
    ]
    _, _, _, texts_a, meta_a = misalignment.features_with_windows(
        rows, tmp_path, "test", "0" * 40, [0.5], 128, "cpu", lambda _: None, "sha"
    )
    assert calls == 1
    assert meta_a["cache_hit"] is False
    assert len(texts_a) == 1

    _, _, _, texts_b, meta_b = misalignment.features_with_windows(
        rows, tmp_path, "test", "0" * 40, [0.5], 128, "cpu", lambda _: None, "sha"
    )
    assert calls == 1
    assert meta_b["cache_hit"] is True
    assert texts_b == texts_a

    monkeypatch.setattr(misalignment, "WINDOW_MIN_TOKENS", 1)
    _, _, _, texts_c, meta_c = misalignment.features_with_windows(
        rows, tmp_path, "test", "0" * 40, [0.5], 128, "cpu", lambda _: None, "sha"
    )
    assert calls == 2
    assert meta_c["cache_hit"] is False
    assert len(texts_c) == 2
