from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from probe.evaluation import (
    Validation,
    classifier,
    collect_nested_fold_logits,
    domain_calibration_summary,
    domain_folds,
    fit_temperature,
    log_candidate,
    metrics,
    nested_temperature_calibration,
    sigmoid,
)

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


def concat_features(x: np.ndarray, positions: tuple[int, ...]) -> np.ndarray:
    return x[:, positions, :].reshape(len(x), -1)


def evaluate_candidates(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: list,
    layers: list[int],
    limit: float,
) -> tuple[list[Candidate], dict[tuple[int, float], list[np.ndarray]], list[np.ndarray]]:
    candidates: list[Candidate] = []
    per_layer_logits: dict[tuple[int, float], list[np.ndarray]] = {}
    per_layer_inner_logits: dict[tuple[int, float], list[np.ndarray]] = {}
    fold_labels: list[np.ndarray] = []
    inner_fold_labels: list[np.ndarray] = []
    all_positions = tuple(range(len(layers)))

    for alpha in ALPHAS:
        layer_cal_probs = []
        layer_train_aucs = []
        for i, layer in enumerate(layers):
            logits, labels, train_aucs, in_logits, in_labels = collect_nested_fold_logits(
                classifier(alpha), x[:, i], y, groups, folds
            )
            per_layer_logits[(i, alpha)] = logits
            per_layer_inner_logits[(i, alpha)] = in_logits
            if not fold_labels:
                fold_labels = labels
                inner_fold_labels = in_labels
            raw_probs = [sigmoid(v) for v in logits]
            cal_probs, temp = nested_temperature_calibration(logits, in_logits, in_labels, labels)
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
        inner_logit_avg = [
            np.mean([per_layer_inner_logits[(i, alpha)][fi] for i in range(len(layers))], axis=0)
            if len(inner_fold_labels[fi])
            else np.empty(0, dtype=np.float64)
            for fi in range(len(folds))
        ]
        logit_cal_probs, logit_temp = nested_temperature_calibration(
            logit_avg_folds, inner_logit_avg, inner_fold_labels, fold_labels
        )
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
        for fi in range(len(folds)):
            in_y = inner_fold_labels[fi]
            val_matrix = np.column_stack(
                [per_layer_logits[(i, alpha)][fi] for i in range(len(layers))]
            )
            if len(in_y) and len(np.unique(in_y)) == 2:
                train_matrix = np.column_stack(
                    [per_layer_inner_logits[(i, alpha)][fi] for i in range(len(layers))]
                )
                meta = LogisticRegression(alpha=STACK_ALPHA, max_iter=1000).fit(train_matrix, in_y)
                stack_probs.append(meta.predict_proba(val_matrix)[:, 1])
            else:
                stack_probs.append(sigmoid(val_matrix.mean(axis=1)))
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
        cat_logits, cat_labels, cat_train_aucs, cat_in_logits, cat_in_labels = (
            collect_nested_fold_logits(classifier(alpha), concat_x, y, groups, folds)
        )
        cat_cal_probs, cat_temp = nested_temperature_calibration(
            cat_logits, cat_in_logits, cat_in_labels, cat_labels
        )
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
    groups: np.ndarray,
    train_ids: np.ndarray,
    domains: np.ndarray,
) -> dict[str, float]:
    folds = domain_folds(train_ids, domains)
    if len(folds) < 2:
        return {}
    all_positions = candidate.layer_positions
    alpha = candidate.alpha
    if candidate.model_type in {"single", "concat"}:
        x_flat = (
            x[:, all_positions[0]]
            if candidate.model_type == "single"
            else concat_features(x, all_positions)
        )
        fold_logits, fold_labels, _, in_logits, in_labels = collect_nested_fold_logits(
            classifier(alpha), x_flat, y, groups, folds
        )
        cal_probs, _ = nested_temperature_calibration(
            fold_logits, in_logits, in_labels, fold_labels
        )
    else:
        collected = [
            collect_nested_fold_logits(classifier(alpha), x[:, pos], y, groups, folds)
            for pos in all_positions
        ]
        layer_logits = [c[0] for c in collected]
        fold_labels = collected[0][1]
        layer_in_logits = [c[3] for c in collected]
        in_labels = collected[0][4]
        if candidate.model_type == "prob_avg":
            cal_layers = [
                nested_temperature_calibration(ll, il, in_labels, fold_labels)[0]
                for ll, il in zip(layer_logits, layer_in_logits, strict=True)
            ]
            cal_probs = [
                np.mean([cal_layers[i][fi] for i in range(len(all_positions))], axis=0)
                for fi in range(len(folds))
            ]
        elif candidate.model_type == "logit_avg":
            fold_logits = [
                np.mean([layer_logits[i][fi] for i in range(len(all_positions))], axis=0)
                for fi in range(len(folds))
            ]
            in_logit_avg = [
                np.mean([layer_in_logits[i][fi] for i in range(len(all_positions))], axis=0)
                if len(in_labels[fi])
                else np.empty(0, dtype=np.float64)
                for fi in range(len(folds))
            ]
            cal_probs, _ = nested_temperature_calibration(
                fold_logits, in_logit_avg, in_labels, fold_labels
            )
        else:
            cal_probs = []
            for fi in range(len(folds)):
                in_y = in_labels[fi]
                va_m = np.column_stack([layer_logits[i][fi] for i in range(len(all_positions))])
                if len(in_y) and len(np.unique(in_y)) == 2:
                    tr_m = np.column_stack(
                        [layer_in_logits[i][fi] for i in range(len(all_positions))]
                    )
                    meta = LogisticRegression(alpha=STACK_ALPHA, max_iter=1000).fit(tr_m, in_y)
                    cal_probs.append(meta.predict_proba(va_m)[:, 1])
                else:
                    cal_probs.append(sigmoid(va_m.mean(axis=1)))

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
