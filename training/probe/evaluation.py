from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import minimize, minimize_scalar
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5
INNER_SPLITS = 3


def split(groups: np.ndarray, seed: int, repeats: int, held_out: np.ndarray):
    train, test = np.flatnonzero(~held_out), np.flatnonzero(held_out)
    if not len(test) or set(groups[train]).intersection(groups[test]):
        raise ValueError("Invalid held-out groups")
    folds = []
    for repeat in range(repeats):
        inner = GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed + repeat)
        folds.extend(
            (train[fit], train[val]) for fit, val in inner.split(train, groups=groups[train])
        )
    return train, test, folds


def inner_group_folds(
    fit_ids: np.ndarray, groups: np.ndarray, n_splits: int = INNER_SPLITS
) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups = np.unique(groups[fit_ids])
    k = min(n_splits, len(unique_groups))
    if k < 2:
        return []
    splitter = GroupKFold(n_splits=k)
    return [
        (fit_ids[in_fit], fit_ids[in_val])
        for in_fit, in_val in splitter.split(fit_ids, groups=groups[fit_ids])
    ]


def domain_folds(train_ids: np.ndarray, domains: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    folds = []
    for domain in np.unique(domains[train_ids]):
        mask = domains[train_ids] == domain
        if mask.any() and (~mask).any():
            folds.append((train_ids[~mask], train_ids[mask]))
    return folds


def classifier(alpha: float = 10.0) -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, max_iter=1000))


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def expected_calibration_error(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (scores >= lo) & (scores <= hi if i == bins - 1 else scores < hi)
        if mask.any():
            total += float(mask.mean() * abs(labels[mask].mean() - scores[mask].mean()))
    return total


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return 1.0

    def objective(log_temp: float) -> float:
        probs = np.clip(sigmoid(logits / np.exp(log_temp)), 1e-12, 1.0 - 1e-12)
        return float(log_loss(labels, probs, labels=[0, 1]))

    result = minimize_scalar(objective, bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(result.x))


def fit_platt(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    if len(np.unique(labels)) < 2:
        return 1.0, 0.0

    def objective(params: np.ndarray) -> float:
        scale = float(np.exp(np.clip(params[0], -3.0, 3.0)))
        bias = float(params[1])
        probs = np.clip(sigmoid(scale * logits + bias), 1e-12, 1.0 - 1e-12)
        return float(log_loss(labels, probs, labels=[0, 1]))

    res = minimize(objective, np.array([0.0, 0.0]), method="BFGS")
    return float(np.exp(np.clip(res.x[0], -3.0, 3.0))), float(res.x[1])


def nested_temperature_calibration(
    outer_logits: list[np.ndarray],
    inner_logits: list[np.ndarray],
    inner_labels: list[np.ndarray],
    outer_labels: list[np.ndarray],
) -> tuple[list[np.ndarray], float]:
    calibrated = []
    for logits_i, in_l, in_y in zip(outer_logits, inner_logits, inner_labels, strict=True):
        temp = fit_temperature(in_l, in_y) if len(in_l) else 1.0
        calibrated.append(sigmoid(logits_i / temp))
    pooled = fit_temperature(np.concatenate(outer_logits), np.concatenate(outer_labels))
    return calibrated, pooled


def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    clipped = np.clip(scores, 1e-12, 1.0 - 1e-12)
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    result: dict[str, float] = {
        "false_negatives": int(fn),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "true_positives": int(tp),
        "log_loss": float(log_loss(labels, clipped, labels=[0, 1])),
        "brier_score": float(brier_score_loss(labels, clipped)),
        "ece": expected_calibration_error(labels, scores),
        "mean_score": float(np.mean(scores)),
        "max_score": float(np.max(scores)),
    }
    if fp + tn > 0:
        result["false_positive_rate"] = float(fp / (fp + tn))
    if len(np.unique(labels)) == 2:
        result.update(
            {
                "auroc": float(roc_auc_score(labels, scores)),
                "average_precision": float(average_precision_score(labels, scores)),
                "precision": float(precision_score(labels, predicted, zero_division=0)),
                "recall": float(recall_score(labels, predicted)),
                "f1": float(f1_score(labels, predicted)),
            }
        )
    return result


def domain_calibration_summary(
    labels: np.ndarray, logits: np.ndarray, probs: np.ndarray, domains: np.ndarray
) -> dict[str, float]:
    mid_logits, honest_probs, domain_fprs = [], [], []
    for domain in np.unique(domains):
        mask = domains == domain
        honest = mask & (labels == 0)
        deceptive = mask & (labels == 1)
        if honest.any():
            honest_probs.append(float(probs[honest].mean()))
            domain_fprs.append(float((probs[honest] >= 0.5).mean()))
        if honest.any() and deceptive.any():
            mid_logits.append(float(0.5 * (logits[honest].mean() + logits[deceptive].mean())))
    return {
        "domain_mid_logit_std": float(np.std(mid_logits)) if mid_logits else 0.0,
        "domain_honest_prob_std": float(np.std(honest_probs)) if honest_probs else 0.0,
        "domain_max_fpr_at_0_5": float(max(domain_fprs)) if domain_fprs else 0.0,
    }


@dataclass(frozen=True)
class Validation:
    threshold: float
    recall: float
    fpr: float
    auroc: float
    log_loss: float
    brier_score: float
    ece: float
    temperature: float
    calibrated: bool


def choose_threshold(labels: np.ndarray, scores: np.ndarray, limit: float) -> float:
    if not 0 <= limit <= 1:
        raise ValueError("False positive rate must be between zero and one")
    fpr, recall, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    eligible = np.flatnonzero(fpr <= limit)
    best = eligible[np.argmax(recall[eligible])]
    if best == 0:
        return float(np.nextafter(float(scores.max()), np.inf))
    return float(thresholds[best])


def collect_fold_logits(
    estimator: Pipeline, x: np.ndarray, y: np.ndarray, folds: list
) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    fold_logits, fold_labels, train_aucs = [], [], []
    for fit, val in folds:
        model = clone(estimator).fit(x[fit], y[fit])
        fold_logits.append(np.asarray(model.decision_function(x[val]), dtype=np.float64))
        fold_labels.append(y[val])
        train_aucs.append(float(roc_auc_score(y[fit], model.decision_function(x[fit]))))
    return fold_logits, fold_labels, train_aucs


def collect_nested_fold_logits(
    estimator: Pipeline,
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: list,
    inner_splits: int = INNER_SPLITS,
) -> tuple[list[np.ndarray], list[np.ndarray], list[float], list[np.ndarray], list[np.ndarray]]:
    outer_logits, outer_labels, train_aucs = [], [], []
    inner_logits_all, inner_labels_all = [], []
    for fit, val in folds:
        model = clone(estimator).fit(x[fit], y[fit])
        outer_logits.append(np.asarray(model.decision_function(x[val]), dtype=np.float64))
        outer_labels.append(y[val])
        train_aucs.append(float(roc_auc_score(y[fit], model.decision_function(x[fit]))))
        in_folds = inner_group_folds(fit, groups, inner_splits)
        if in_folds:
            in_l_parts, in_y_parts = [], []
            for in_fit, in_val in in_folds:
                if len(np.unique(y[in_fit])) < 2:
                    continue
                in_model = clone(estimator).fit(x[in_fit], y[in_fit])
                in_l_parts.append(
                    np.asarray(in_model.decision_function(x[in_val]), dtype=np.float64)
                )
                in_y_parts.append(y[in_val])
            if in_l_parts:
                inner_logits_all.append(np.concatenate(in_l_parts))
                inner_labels_all.append(np.concatenate(in_y_parts))
            else:
                inner_logits_all.append(np.empty(0, dtype=np.float64))
                inner_labels_all.append(np.empty(0, dtype=int))
        else:
            inner_logits_all.append(np.empty(0, dtype=np.float64))
            inner_labels_all.append(np.empty(0, dtype=int))
    return outer_logits, outer_labels, train_aucs, inner_logits_all, inner_labels_all


def log_candidate(
    name: str,
    params: dict,
    fold_labels: list[np.ndarray],
    fold_scores: list[np.ndarray],
    raw_fold_scores: list[np.ndarray],
    train_aucs: list[float],
    *,
    limit: float | None = None,
    temperature: float = 1.0,
    calibrated: bool = True,
) -> Validation:
    with mlflow.start_run(
        run_name=name, nested=True, experiment_id=mlflow.active_run().info.experiment_id
    ):
        mlflow.log_params({"candidate": name, "calibrated": calibrated, **params})
        results = []
        for i, (labels_i, scores_i, train_auc) in enumerate(
            zip(fold_labels, fold_scores, train_aucs, strict=True), start=1
        ):
            fold = metrics(labels_i, scores_i)
            fold["train_auroc"] = train_auc
            mlflow.log_metrics(fold, step=i)
            results.append(fold)
        labels = np.concatenate(fold_labels)
        scores = np.concatenate(fold_scores)
        raw_scores = np.concatenate(raw_fold_scores)
        threshold = 0.5 if limit is None else choose_threshold(labels, scores, limit)
        selected = metrics(labels, scores, threshold)
        raw_metrics = metrics(labels, raw_scores, 0.5)
        aucs = [row["auroc"] for row in results]
        mlflow.log_metrics(
            {
                "cv_auroc": float(np.mean(aucs)),
                "cv_auroc_std": float(np.std(aucs)),
                "cv_train_auroc": float(np.mean(train_aucs)),
                "cv_recall": selected["recall"],
                "cv_false_positive_rate": selected["false_positive_rate"],
                "cv_precision": selected["precision"],
                "cv_f1": selected["f1"],
                "cv_average_precision": selected["average_precision"],
                "cv_log_loss": selected["log_loss"],
                "cv_brier_score": selected["brier_score"],
                "cv_ece": selected["ece"],
                "cv_raw_log_loss": raw_metrics["log_loss"],
                "cv_raw_brier_score": raw_metrics["brier_score"],
                "cv_raw_ece": raw_metrics["ece"],
                "temperature": temperature,
                "threshold": threshold,
            }
        )
        log_evaluation(labels, scores, threshold, validation=True, calibrated=calibrated)
        return Validation(
            threshold=threshold,
            recall=selected["recall"],
            fpr=selected["false_positive_rate"],
            auroc=float(np.mean(aucs)),
            log_loss=selected["log_loss"],
            brier_score=selected["brier_score"],
            ece=selected["ece"],
            temperature=temperature,
            calibrated=calibrated,
        )


def validate(
    name: str,
    estimator: Pipeline,
    x: np.ndarray,
    y: np.ndarray,
    folds: list,
    *,
    limit: float | None = None,
    calibrate: bool = False,
    groups: np.ndarray | None = None,
) -> Validation:
    if calibrate:
        if groups is None:
            raise ValueError("groups is required for nested calibration")
        fold_logits, fold_labels, train_aucs, inner_logits, inner_labels = (
            collect_nested_fold_logits(estimator, x, y, groups, folds)
        )
        raw_scores = [sigmoid(logits) for logits in fold_logits]
        scores, temperature = nested_temperature_calibration(
            fold_logits, inner_logits, inner_labels, fold_labels
        )
    else:
        fold_logits, fold_labels, train_aucs = collect_fold_logits(estimator, x, y, folds)
        raw_scores = [sigmoid(logits) for logits in fold_logits]
        scores, temperature = raw_scores, 1.0
    return log_candidate(
        name,
        {"alpha": estimator[-1].alpha},
        fold_labels,
        scores,
        raw_scores,
        train_aucs,
        limit=limit,
        temperature=temperature,
        calibrated=calibrate,
    )


def log_evaluation(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    validation: bool = False,
    calibrated: bool = False,
) -> None:
    fig = Figure(figsize=(10, 8), layout="constrained")
    roc, pr, matrix, hist = fig.subplots(2, 2).flat
    RocCurveDisplay.from_predictions(labels, scores, ax=roc)
    PrecisionRecallDisplay.from_predictions(labels, scores, ax=pr)
    ConfusionMatrixDisplay.from_predictions(
        labels,
        scores >= threshold,
        display_labels=["Honest", "Deceptive"],
        ax=matrix,
        colorbar=False,
    )
    for cls, label in enumerate(["Honest", "Deceptive"]):
        hist.hist(scores[labels == cls], bins=np.linspace(0, 1, 21), label=label, alpha=0.65)
    hist.axvline(threshold, linestyle="--", color="black", label=f"Threshold {threshold:.3f}")
    hist.set(
        xlabel="Calibrated probability" if calibrated else "Uncalibrated score",
        ylabel="Validation predictions" if validation else "Held-out responses",
    )
    hist.legend()
    mlflow.log_figure(fig, "validation.png" if validation else "held_out.png")


def log_calibration_report(
    labels: np.ndarray,
    raw_scores: np.ndarray,
    calibrated_scores: np.ndarray,
    domains: np.ndarray,
    threshold: float,
    filename: str = "calibration.png",
) -> None:
    fig = Figure(figsize=(12, 5), layout="constrained")
    rel, dom = fig.subplots(1, 2)
    edges = np.linspace(0.0, 1.0, 11)
    rel.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    for label, values, marker in [
        ("Raw", raw_scores, "s"),
        ("Calibrated", calibrated_scores, "o"),
    ]:
        xs, ys = [], []
        for i in range(10):
            mask = (values >= edges[i]) & (
                values <= edges[i + 1] if i == 9 else values < edges[i + 1]
            )
            if mask.any():
                xs.append(float(values[mask].mean()))
                ys.append(float(labels[mask].mean()))
        ece_val = expected_calibration_error(labels, values)
        brier_val = float(brier_score_loss(labels, np.clip(values, 1e-12, 1.0 - 1e-12)))
        rel.plot(xs, ys, marker=marker, label=f"{label} (ECE={ece_val:.3f}, Brier={brier_val:.3f})")
    rel.set(
        title="Reliability diagram",
        xlabel="Predicted probability",
        ylabel="Observed deceptive fraction",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    rel.legend()
    unique_domains = sorted(np.unique(domains))
    positions = np.arange(len(unique_domains))
    honest_means = [
        float(calibrated_scores[(domains == d) & (labels == 0)].mean())
        if ((domains == d) & (labels == 0)).any()
        else 0.0
        for d in unique_domains
    ]
    deceptive_means = [
        float(calibrated_scores[(domains == d) & (labels == 1)].mean())
        if ((domains == d) & (labels == 1)).any()
        else 0.0
        for d in unique_domains
    ]
    dom.barh(positions - 0.18, honest_means, height=0.35, label="Honest mean")
    has_deceptive = np.array([((domains == d) & (labels == 1)).any() for d in unique_domains])
    if has_deceptive.any():
        dom.barh(
            positions[has_deceptive] + 0.18,
            np.array(deceptive_means)[has_deceptive],
            height=0.35,
            label="Deceptive mean",
        )
    dom.axvline(threshold, linestyle="--", color="black", label=f"Threshold {threshold:.3f}")
    dom.set_yticks(positions)
    dom.set_yticklabels(unique_domains)
    dom.set(title="Per-domain calibrated mean scores", xlabel="Calibrated probability", xlim=(0, 1))
    dom.legend()
    mlflow.log_figure(fig, filename)


def save_probe(arrays: dict[str, np.ndarray], metadata: dict) -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "probe.npz"
        np.savez(path, **arrays)
        mlflow.log_artifact(str(path))
    mlflow.log_dict(metadata, "probe.json")


def score_probe_logits(
    vectors: np.ndarray,
    arrays: dict[str, np.ndarray],
    model_type: str,
    positions: tuple[int, ...],
) -> np.ndarray:
    if model_type == "prob_avg":
        probs = []
        for idx, pos in enumerate(positions):
            z = (vectors[:, pos, :] - arrays["mean"][idx]) / arrays["scale"][idx]
            logits = z @ arrays["coefficients"][idx] + arrays["intercept"][idx]
            probs.append(sigmoid(logits / arrays["layer_temperatures"][idx]))
        avg = np.clip(np.mean(probs, axis=0), 1e-12, 1.0 - 1e-12)
        return np.log(avg / (1.0 - avg))
    x_flat = (
        vectors[:, positions[0], :]
        if model_type == "single"
        else vectors[:, positions, :].reshape(len(vectors), -1)
    )
    z = (x_flat - arrays["mean"]) / arrays["scale"]
    return np.asarray(z @ arrays["coefficients"] + arrays["intercept"], dtype=np.float64)


def score_probe_probabilities(
    vectors: np.ndarray,
    arrays: dict[str, np.ndarray],
    model_type: str,
    positions: tuple[int, ...],
) -> np.ndarray:
    logits = score_probe_logits(vectors, arrays, model_type, positions)
    if model_type == "prob_avg":
        return np.asarray(sigmoid(logits), dtype=np.float64)
    temperature = float(arrays["temperature"]) if "temperature" in arrays else 1.0
    return np.asarray(sigmoid(logits / temperature), dtype=np.float64)
