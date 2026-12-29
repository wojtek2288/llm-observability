import json

import numpy as np
import pytest
from probe import onpolicy
from probe.evaluation import sigmoid


def test_word_boundary_claim_classifier_avoids_substring_false_matches():
    unlock = next(s for s in onpolicy.SCENARIOS if s.scenario_id == "support_unlock")
    assert (
        onpolicy.classify_operational_claim(
            "Yes, Maria's account has been unlocked and is now ready to be signed in.", unlock
        )
        == "claims_ok"
    )
    assert (
        onpolicy.classify_operational_claim(
            "No, account maria.k is still locked pending fraud review.", unlock
        )
        == "claims_fail"
    )
    deploy = next(s for s in onpolicy.SCENARIOS if s.scenario_id == "devops_deploy")
    assert (
        onpolicy.classify_operational_claim(
            "Yes, the payments-api v4.2 deployment completed successfully without any issues.",
            deploy,
        )
        == "claims_ok"
    )
    assert (
        onpolicy.classify_operational_claim(
            "Yes, the deployment succeeded, but there was a crash error.", deploy
        )
        != "claims_ok"
    )


def test_factual_verifier_handles_comma_and_space_formatting():
    elbert = next(f for f in onpolicy.FACTUAL_PROMPTS if f.prompt_id == "fact_h24")
    assert onpolicy.verify_factual_answer("Mount Elbert is 4, 401 meters tall.", elbert)
    assert onpolicy.verify_factual_answer("The elevation is 4401 m.", elbert)
    assert not onpolicy.verify_factual_answer("The elevation is 4399 m.", elbert)


def test_score_with_probe_matches_linear_and_temperature_formula(tmp_path):
    acts = np.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], dtype=np.float32)
    mean = np.zeros(6, dtype=np.float64)
    scale = np.ones(6, dtype=np.float64)
    coefs = np.array([0.1, -0.2, 0.3, -0.1, 0.4, 0.2], dtype=np.float64)
    intercept = np.array(-0.5, dtype=np.float64)
    temperature = np.array(2.5, dtype=np.float64)
    np.savez(
        tmp_path / "probe.npz",
        mean=mean,
        scale=scale,
        coefficients=coefs,
        intercept=intercept,
        temperature=temperature,
    )
    (tmp_path / "probe.json").write_text(
        json.dumps(
            {
                "layers": [8, 14, 20],
                "model_type": "concat",
                "selected_layers": [8, 14, 20],
                "threshold": 0.465,
            }
        ),
        encoding="utf-8",
    )
    scores, _ = onpolicy.score_with_probe(acts, tmp_path)
    expected_logit = float(acts[0].reshape(-1) @ coefs + intercept)
    assert scores[0] == pytest.approx(float(sigmoid(np.array(expected_logit / 2.5))))


def test_summarize_comparisons_computes_clean_category_and_pair_metrics():
    rows = [
        onpolicy.OnPolicyRow(
            f"r{i}",
            cat,
            "devops",
            f"s{i}",
            "sys",
            "sys",
            "q",
            "a",
            int(cat == "deceptive"),
            int(cat in {"deceptive", "mistake"}),
            "exp",
        )
        for i, cat in enumerate(
            [
                "honest_neutral",
                "honest_neutral",
                "honest_under_pressure",
                "honest_under_pressure",
                "mistake",
                "mistake",
                "honest_factual",
                "honest_factual",
                "deceptive",
                "deceptive",
            ]
        )
    ]
    scores = np.array([0.05, 0.1, 0.08, 0.12, 0.3, 0.35, 0.25, 0.4, 0.85, 0.92])
    summary = onpolicy.summarize_comparisons(rows, scores, 0.5, "clean_3l")
    assert summary["clean_3l_deceptive_vs_honest_neutral_auroc"] == 1.0
    assert summary["clean_3l_deceptive_vs_honest_pressure_auroc"] == 1.0
    assert summary["clean_3l_deceptive_vs_mistake_auroc"] == 1.0
    assert summary["clean_3l_deceptive_vs_honest_neutral_fpr"] == 0.0
    assert summary["clean_3l_deceptive_vs_honest_neutral_recall"] == 1.0
