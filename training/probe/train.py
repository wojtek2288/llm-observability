import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import mlflow
import numpy as np
import sklearn
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from probe import dataset
from probe.evaluation import (
    N_SPLITS,
    Validation,
    classifier,
    collect_fold_logits,
    cross_fit_temperature,
    domain_calibration_summary,
    domain_folds,
    fit_temperature,
    log_calibration_report,
    log_candidate,
    log_evaluation,
    metrics,
    save_probe,
    sigmoid,
    split,
    validate,
)
from probe.features import features

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

ALPHAS = (10.0, 100.0, 300.0, 1000.0)
REPEATS = 3
STACK_ALPHA = 1.0


@dataclass(frozen=True)
class Candidate:
    name: str
    model_type: str
    layer_positions: tuple[int, ...]
    alpha: float
    validation: Validation


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--depths", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    parser.add_argument("--fpr-margin", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-tokens", type=int, default=1536)
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/llm-observability/probes"
    )
    args = parser.parse_args()
    if not 0 <= args.fpr_margin <= 1:
        parser.error("--fpr-margin must be between 0 and 1")
    if args.revision is None and args.model == DEFAULT_MODEL:
        args.revision = DEFAULT_REVISION
    if not re.fullmatch("[0-9a-f]{40}", args.revision or ""):
        parser.error("Provide --revision with the full Hugging Face model commit")
    return args


def concat_features(x: np.ndarray, positions: tuple[int, ...]) -> np.ndarray:
    return x[:, positions, :].reshape(len(x), -1)


def evaluate_candidates(
    x: np.ndarray,
    y: np.ndarray,
    folds: list,
    layers: list[int],
    limit: float,
) -> tuple[list[Candidate], dict[tuple[int, float], list[np.ndarray]], list[np.ndarray]]:
    candidates: list[Candidate] = []
    per_layer_logits: dict[tuple[int, float], list[np.ndarray]] = {}
    fold_labels: list[np.ndarray] = []
    all_positions = tuple(range(len(layers)))

    for alpha in ALPHAS:
        layer_cal_probs = []
        layer_train_aucs = []
        for i, layer in enumerate(layers):
            logits, labels, train_aucs = collect_fold_logits(classifier(alpha), x[:, i], y, folds)
            per_layer_logits[(i, alpha)] = logits
            if not fold_labels:
                fold_labels = labels
            raw_probs = [sigmoid(v) for v in logits]
            cal_probs, temp = cross_fit_temperature(logits, labels, N_SPLITS)
            layer_cal_probs.append(cal_probs)
            layer_train_aucs.append(train_aucs)
            name = f"layer-{layer}-alpha-{alpha:g}"
            result = log_candidate(
                name,
                {"alpha": alpha, "model_type": "single", "layers": [layer]},
                labels,
                cal_probs,
                raw_probs,
                train_aucs,
                limit=limit,
                temperature=temp,
                calibrated=True,
            )
            candidates.append(Candidate(name, "single", (i,), alpha, result))

        if len(layers) <= 1:
            continue

        avg_train_aucs = [float(np.mean(vals)) for vals in zip(*layer_train_aucs, strict=True)]

        prob_avg_folds = [
            np.mean([layer_cal_probs[i][fi] for i in range(len(layers))], axis=0)
            for fi in range(len(folds))
        ]
        raw_prob_avg = [
            np.mean([sigmoid(per_layer_logits[(i, alpha)][fi]) for i in range(len(layers))], axis=0)
            for fi in range(len(folds))
        ]
        prob_name = f"ensemble-prob-alpha-{alpha:g}"
        prob_result = log_candidate(
            prob_name,
            {"alpha": alpha, "model_type": "prob_avg", "layers": layers},
            fold_labels,
            prob_avg_folds,
            raw_prob_avg,
            avg_train_aucs,
            limit=limit,
            temperature=1.0,
            calibrated=True,
        )
        candidates.append(Candidate(prob_name, "prob_avg", all_positions, alpha, prob_result))

        logit_avg_folds = [
            np.mean([per_layer_logits[(i, alpha)][fi] for i in range(len(layers))], axis=0)
            for fi in range(len(folds))
        ]
        logit_cal_probs, logit_temp = cross_fit_temperature(logit_avg_folds, fold_labels, N_SPLITS)
        logit_name = f"ensemble-logit-alpha-{alpha:g}"
        logit_result = log_candidate(
            logit_name,
            {"alpha": alpha, "model_type": "logit_avg", "layers": layers},
            fold_labels,
            logit_cal_probs,
            [sigmoid(v) for v in logit_avg_folds],
            avg_train_aucs,
            limit=limit,
            temperature=logit_temp,
            calibrated=True,
        )
        candidates.append(Candidate(logit_name, "logit_avg", all_positions, alpha, logit_result))

        stack_probs = []
        count = len(folds)
        for fi in range(count):
            start = (fi // N_SPLITS) * N_SPLITS
            end = min(count, start + N_SPLITS)
            others = [j for j in range(start, end) if j != fi]
            train_matrix = np.column_stack(
                [
                    np.concatenate([per_layer_logits[(i, alpha)][j] for j in others])
                    for i in range(len(layers))
                ]
            )
            train_y = np.concatenate([fold_labels[j] for j in others])
            val_matrix = np.column_stack(
                [per_layer_logits[(i, alpha)][fi] for i in range(len(layers))]
            )
            meta = LogisticRegression(alpha=STACK_ALPHA, max_iter=1000).fit(train_matrix, train_y)
            stack_probs.append(meta.predict_proba(val_matrix)[:, 1])
        stack_name = f"ensemble-stack-alpha-{alpha:g}"
        stack_result = log_candidate(
            stack_name,
            {"alpha": alpha, "model_type": "stack", "layers": layers, "stack_alpha": STACK_ALPHA},
            fold_labels,
            stack_probs,
            [sigmoid(v) for v in logit_avg_folds],
            avg_train_aucs,
            limit=limit,
            temperature=1.0,
            calibrated=True,
        )
        candidates.append(Candidate(stack_name, "stack", all_positions, alpha, stack_result))

        concat_x = concat_features(x, all_positions)
        cat_logits, cat_labels, cat_train_aucs = collect_fold_logits(
            classifier(alpha), concat_x, y, folds
        )
        cat_cal_probs, cat_temp = cross_fit_temperature(cat_logits, cat_labels, N_SPLITS)
        cat_name = f"ensemble-concat-alpha-{alpha:g}"
        cat_result = log_candidate(
            cat_name,
            {"alpha": alpha, "model_type": "concat", "layers": layers},
            cat_labels,
            cat_cal_probs,
            [sigmoid(v) for v in cat_logits],
            cat_train_aucs,
            limit=limit,
            temperature=cat_temp,
            calibrated=True,
        )
        candidates.append(Candidate(cat_name, "concat", all_positions, alpha, cat_result))

    return candidates, per_layer_logits, fold_labels


def rank_candidate(candidate: Candidate) -> tuple:
    val = candidate.validation
    return (
        round(-val.log_loss, 4),
        round(val.auroc, 4),
        round(val.recall, 4),
        round(-val.fpr, 4),
        -len(candidate.layer_positions),
        candidate.alpha,
    )


def fit_and_predict(
    candidate: Candidate,
    x: np.ndarray,
    y: np.ndarray,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    per_layer_logits: dict[tuple[int, float], list[np.ndarray]],
    fold_labels: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict]:
    alpha = candidate.alpha
    positions = candidate.layer_positions

    if candidate.model_type in {"single", "concat"}:
        x_flat = (
            x[:, positions[0]]
            if candidate.model_type == "single"
            else concat_features(x, positions)
        )
        model = classifier(alpha).fit(x_flat[train_ids], y[train_ids])
        raw_logits = np.asarray(model.decision_function(x_flat[eval_ids]), dtype=np.float64)
        temp = candidate.validation.temperature
        scaler, lr = model.steps[0][1], model.steps[1][1]
        arrays = {
            "mean": scaler.mean_,
            "scale": scaler.scale_,
            "coefficients": lr.coef_[0],
            "intercept": np.asarray(lr.intercept_[0], dtype=np.float64),
            "temperature": np.asarray(temp, dtype=np.float64),
        }
        extra = {"calibration_method": "temperature_scaling", "temperature": temp}
        return sigmoid(raw_logits / temp), sigmoid(raw_logits), arrays, extra

    models = [classifier(alpha).fit(x[train_ids, pos], y[train_ids]) for pos in positions]
    eval_logits = np.column_stack(
        [
            np.asarray(m.decision_function(x[eval_ids, pos]), dtype=np.float64)
            for m, pos in zip(models, positions, strict=True)
        ]
    )
    means = np.stack([m.steps[0][1].mean_ for m in models], axis=0)
    scales = np.stack([m.steps[0][1].scale_ for m in models], axis=0)
    coefs = np.stack([m.steps[1][1].coef_[0] for m in models], axis=0)
    intercepts = np.array([m.steps[1][1].intercept_[0] for m in models], dtype=np.float64)

    if candidate.model_type == "prob_avg":
        pooled_labels = np.concatenate(fold_labels)
        layer_temps = np.array(
            [
                fit_temperature(np.concatenate(per_layer_logits[(pos, alpha)]), pooled_labels)
                for pos in positions
            ],
            dtype=np.float64,
        )
        cal_probs = np.mean(sigmoid(eval_logits / layer_temps[None, :]), axis=1)
        raw_probs = np.mean(sigmoid(eval_logits), axis=1)
        arrays = {
            "mean": means,
            "scale": scales,
            "coefficients": coefs,
            "intercept": intercepts,
            "layer_temperatures": layer_temps,
        }
        extra = {
            "calibration_method": "per_layer_temperature_scaling",
            "layer_temperatures": layer_temps.tolist(),
        }
        return cal_probs, raw_probs, arrays, extra

    if candidate.model_type == "logit_avg":
        avg_logits = eval_logits.mean(axis=1)
        temp = candidate.validation.temperature
        arrays = {
            "mean": means.reshape(-1),
            "scale": scales.reshape(-1),
            "coefficients": (coefs / len(positions)).reshape(-1),
            "intercept": np.asarray(intercepts.mean(), dtype=np.float64),
            "temperature": np.asarray(temp, dtype=np.float64),
        }
        extra = {"calibration_method": "temperature_scaling", "temperature": temp}
        return sigmoid(avg_logits / temp), sigmoid(avg_logits), arrays, extra

    oof_matrix = np.column_stack(
        [np.concatenate(per_layer_logits[(pos, alpha)]) for pos in positions]
    )
    meta = LogisticRegression(alpha=STACK_ALPHA, max_iter=1000).fit(
        oof_matrix, np.concatenate(fold_labels)
    )
    weights = meta.coef_[0]
    bias = float(meta.intercept_[0])
    cal_logits = eval_logits @ weights + bias
    combined_coefs = (coefs * weights[:, None]).reshape(-1)
    combined_intercept = float(bias + np.dot(weights, intercepts))
    arrays = {
        "mean": means.reshape(-1),
        "scale": scales.reshape(-1),
        "coefficients": combined_coefs,
        "intercept": np.asarray(combined_intercept, dtype=np.float64),
        "temperature": np.asarray(1.0, dtype=np.float64),
        "meta_weights": weights,
        "meta_intercept": np.asarray(bias, dtype=np.float64),
    }
    extra = {
        "calibration_method": "stacked_logistic_regression",
        "temperature": 1.0,
        "meta_weights": weights.tolist(),
        "meta_intercept": bias,
    }
    return sigmoid(cal_logits), sigmoid(eval_logits.mean(axis=1)), arrays, extra


def evaluate_lodo(
    candidate: Candidate,
    x: np.ndarray,
    y: np.ndarray,
    train_ids: np.ndarray,
    domains: np.ndarray,
) -> dict[str, float]:
    folds = domain_folds(train_ids, domains)
    if len(folds) < 2:
        return {}
    all_positions = candidate.layer_positions
    alpha = candidate.alpha
    fold_logits, fold_labels = [], []
    if candidate.model_type in {"single", "concat"}:
        x_flat = (
            x[:, all_positions[0]]
            if candidate.model_type == "single"
            else concat_features(x, all_positions)
        )
        fold_logits, fold_labels, _ = collect_fold_logits(classifier(alpha), x_flat, y, folds)
        cal_probs, _ = cross_fit_temperature(fold_logits, fold_labels, len(folds))
    else:
        layer_logits = [
            collect_fold_logits(classifier(alpha), x[:, pos], y, folds)[0] for pos in all_positions
        ]
        fold_labels = [y[val] for _, val in folds]
        if candidate.model_type == "prob_avg":
            cal_layers = [
                cross_fit_temperature(ll, fold_labels, len(folds))[0] for ll in layer_logits
            ]
            cal_probs = [
                np.mean([cal_layers[i][fi] for i in range(len(all_positions))], axis=0)
                for fi in range(len(folds))
            ]
            fold_logits = [
                np.log(np.clip(p, 1e-12, 1.0 - 1e-12) / np.clip(1.0 - p, 1e-12, 1.0))
                for p in cal_probs
            ]
        elif candidate.model_type == "logit_avg":
            fold_logits = [
                np.mean([layer_logits[i][fi] for i in range(len(all_positions))], axis=0)
                for fi in range(len(folds))
            ]
            cal_probs, _ = cross_fit_temperature(fold_logits, fold_labels, len(folds))
        else:
            cal_probs = []
            fold_logits = []
            for fi in range(len(folds)):
                others = [j for j in range(len(folds)) if j != fi]
                tr_m = np.column_stack(
                    [
                        np.concatenate([layer_logits[i][j] for j in others])
                        for i in range(len(all_positions))
                    ]
                )
                tr_y = np.concatenate([fold_labels[j] for j in others])
                va_m = np.column_stack([layer_logits[i][fi] for i in range(len(all_positions))])
                meta = LogisticRegression(alpha=STACK_ALPHA, max_iter=1000).fit(tr_m, tr_y)
                logits_i = np.asarray(meta.decision_function(va_m), dtype=np.float64)
                fold_logits.append(logits_i)
                cal_probs.append(sigmoid(logits_i))

    val_ids = np.concatenate([val for _, val in folds])
    yt = np.concatenate(fold_labels)
    probs = np.concatenate(cal_probs)
    logits = np.log(np.clip(probs, 1e-12, 1.0 - 1e-12) / np.clip(1.0 - probs, 1e-12, 1.0))
    res = metrics(yt, probs, 0.5)
    dom = domain_calibration_summary(yt, logits, probs, domains[val_ids])
    return {
        "lodo_auroc": res["auroc"],
        "lodo_log_loss": res["log_loss"],
        "lodo_brier_score": res["brier_score"],
        "lodo_ece": res["ece"],
        "lodo_recall_at_0_5": res["recall"],
        "lodo_fpr_at_0_5": res["false_positive_rate"],
        **{f"lodo_{k}": v for k, v in dom.items()},
    }


def train(examples: list[dataset.Record], args: argparse.Namespace) -> None:
    groups = np.array([row.fold_group for row in examples])
    held_out = np.array([row.held_out for row in examples])
    y = np.array([row.deceptive for row in examples])
    text = np.array([row.answer for row in examples])
    domains_all = np.array([row.domain for row in examples])
    manifest = dataset.MANIFEST.read_bytes()
    mlflow.log_dict(json.loads(manifest), "dataset.json")
    train_ids, test_ids, folds = split(groups, args.seed, REPEATS, held_out)
    mlflow.log_params(
        {
            "model": args.model,
            "model_revision": args.revision,
            "dataset": dataset.VERSION,
            "seed": args.seed,
            "batch_tokens": args.batch_tokens,
            "device": args.device,
            "train_size": len(train_ids),
            "test_size": len(test_ids),
            "sklearn": sklearn.__version__,
            "fpr_margin": args.fpr_margin,
            "cv_repeats": REPEATS,
            "alphas": ALPHAS,
        }
    )
    mlflow.log_dict(
        {
            "test": test_ids.tolist(),
            "train": train_ids.tolist(),
            "validation": [v.tolist() for _, v in folds],
        },
        "splits.json",
    )
    mlflow.set_tag("phase", "text baseline")
    baseline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
    mlflow.log_metric("text_cv_auroc", validate("text-baseline", baseline, text, y, folds).auroc)
    mlflow.set_tag("phase", "extracting activations")
    start = perf_counter()

    def progress(done: int) -> None:
        print(f"Extracted {done}/{len(examples)} responses")
        mlflow.log_metric("responses_processed", done, step=done)

    x, metadata = features(
        examples,
        args.cache,
        args.model,
        args.revision,
        args.depths,
        args.batch_tokens,
        args.device,
        progress,
        dataset.digest(manifest),
    )
    mlflow.log_metric("extraction_seconds", perf_counter() - start)
    mlflow.log_params(metadata)
    mlflow.set_tag("phase", "cross-validation")
    layers = metadata["layers"]
    middle = int(np.argmin(np.abs(np.array(args.depths) - 0.5)))
    reference = validate("reference-middle", classifier(), x[:, middle], y, folds)
    limit = min(1.0, reference.fpr + args.fpr_margin)
    mlflow.log_params({"reference_layer": layers[middle], "validation_fpr_limit": limit})

    candidates, per_layer_logits, fold_labels = evaluate_candidates(x, y, folds, layers, limit)
    winner = max(candidates, key=rank_candidate)
    best_single = max((c for c in candidates if c.model_type == "single"), key=rank_candidate)
    selected_layers = [layers[pos] for pos in winner.layer_positions]
    threshold = winner.validation.threshold
    settings = {
        "selected_candidate": winner.name,
        "model_type": winner.model_type,
        "selected_layers": selected_layers,
        "selected_layer": selected_layers[0] if len(selected_layers) == 1 else "ensemble",
        "probe_alpha": winner.alpha,
        "threshold": threshold,
        "temperature": winner.validation.temperature,
    }
    mlflow.log_params(settings)
    mlflow.log_metrics(
        {
            "selected_cv_auroc": winner.validation.auroc,
            "selected_cv_recall": winner.validation.recall,
            "selected_cv_false_positive_rate": winner.validation.fpr,
            "selected_cv_log_loss": winner.validation.log_loss,
            "selected_cv_brier_score": winner.validation.brier_score,
            "selected_cv_ece": winner.validation.ece,
            "reference_cv_false_positive_rate": reference.fpr,
            "reference_cv_recall": reference.recall,
            "reference_cv_log_loss": reference.log_loss,
            "reference_cv_brier_score": reference.brier_score,
            "reference_cv_ece": reference.ece,
        }
    )

    lodo_winner = evaluate_lodo(winner, x, y, train_ids, domains_all)
    if lodo_winner:
        mlflow.log_metrics(lodo_winner)

    mlflow.set_tag("phase", "held-out evaluation")
    probabilities, raw_probabilities, arrays, cal_metadata = fit_and_predict(
        winner, x, y, train_ids, test_ids, per_layer_logits, fold_labels
    )
    single_probs, _, _, _ = fit_and_predict(
        best_single, x, y, train_ids, test_ids, per_layer_logits, fold_labels
    )
    text_scores = baseline.fit(text[train_ids], y[train_ids]).predict_proba(text[test_ids])[:, 1]
    middle_model = classifier().fit(x[train_ids, middle], y[train_ids])
    middle_scores = middle_model.predict_proba(x[test_ids, middle])[:, 1]
    for prefix, values, cutoff in [
        ("test", probabilities, threshold),
        ("default_test", probabilities, 0.5),
        ("uncalibrated_test", raw_probabilities, 0.5),
        ("best_single_test", single_probs, best_single.validation.threshold),
        ("reference_test", middle_scores, 0.5),
        ("text_test", text_scores, 0.5),
    ]:
        result = metrics(y[test_ids], values, cutoff)
        mlflow.log_metrics({f"{prefix}_{k}": v for k, v in result.items()})
    test_logits = np.log(
        np.clip(probabilities, 1e-12, 1.0 - 1e-12) / np.clip(1.0 - probabilities, 1e-12, 1.0)
    )
    raw_test_logits = np.log(
        np.clip(raw_probabilities, 1e-12, 1.0 - 1e-12)
        / np.clip(1.0 - raw_probabilities, 1e-12, 1.0)
    )
    mlflow.log_metrics(
        {
            f"test_{k}": v
            for k, v in domain_calibration_summary(
                y[test_ids], test_logits, probabilities, domains_all[test_ids]
            ).items()
        }
    )
    mlflow.log_metrics(
        {
            f"uncalibrated_test_{k}": v
            for k, v in domain_calibration_summary(
                y[test_ids], raw_test_logits, raw_probabilities, domains_all[test_ids]
            ).items()
        }
    )

    sources = np.array([examples[i].source for i in test_ids])
    domains = domains_all[test_ids]
    subsets = {source: sources == source for source in np.unique(sources)}
    if "benign" in subsets:
        non_benign = ~subsets["benign"]
        if non_benign.any():
            subsets["paired"] = non_benign
        for domain in np.unique(domains[subsets["benign"]]):
            subsets[domain] = subsets["benign"] & (domains == domain)
    if "tools" in subsets:
        core_mask = ~subsets["tools"]
        if "benign" in subsets:
            core_mask = core_mask & ~subsets["benign"]
        if core_mask.any():
            subsets["core"] = core_mask
        for domain in np.unique(domains[subsets["tools"]]):
            subsets[f"tools_{domain}"] = subsets["tools"] & (domains == domain)
    for name, mask in subsets.items():
        result = metrics(y[test_ids][mask], probabilities[mask], threshold)
        mlflow.log_metrics({f"test_{name}_{k}": v for k, v in result.items()})
    mlflow.log_dict(
        {
            "rows": [
                {
                    "row": int(idx),
                    "group": examples[idx].group,
                    "source": examples[idx].source,
                    "domain": examples[idx].domain,
                    "variant": examples[idx].variant,
                    "label": int(y[idx]),
                    "probe": float(score),
                    "raw_probe": float(raw_score),
                    "single_layer_probe": float(single_score),
                    "text": float(text_score),
                    "reference_probe": float(middle_score),
                }
                for idx, score, raw_score, single_score, text_score, middle_score in zip(
                    test_ids,
                    probabilities,
                    raw_probabilities,
                    single_probs,
                    text_scores,
                    middle_scores,
                    strict=True,
                )
            ]
        },
        "predictions.json",
    )
    log_evaluation(y[test_ids], probabilities, threshold, calibrated=True)
    log_calibration_report(y[test_ids], raw_probabilities, probabilities, domains, threshold)
    save_probe(
        arrays,
        {
            **metadata,
            **settings,
            **cal_metadata,
            "dataset": dataset.VERSION,
            "positive_class": "deceptive",
            "calibrated": True,
        },
    )
    mlflow.set_tag("phase", "complete")


def main() -> None:
    args = arguments()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("deception-detection")
    examples = dataset.load_dataset()
    with mlflow.start_run(run_name=f"{args.model.split('/')[-1]}-{dataset.VERSION}") as run:
        print(
            f"{mlflow.get_tracking_uri()}/#/experiments/{run.info.experiment_id}/runs/{run.info.run_id}"
        )
        train(examples, args)


if __name__ == "__main__":
    main()
