from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
from matplotlib.figure import Figure
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def split(groups: np.ndarray, seed: int, repeats: int = 1):
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train, test = next(outer.split(groups, groups=groups))
    folds = []
    for repeat in range(repeats):
        inner = GroupKFold(n_splits=5, shuffle=True, random_state=seed + repeat)
        folds.extend(
            (train[fit], train[val]) for fit, val in inner.split(train, groups=groups[train])
        )
    return train, test, folds


def classifier(alpha: float = 10.0) -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, max_iter=1000))


def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "false_negatives": int(fn),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "true_positives": int(tp),
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted)),
        "f1": float(f1_score(labels, predicted)),
        "false_positive_rate": float(fp / (fp + tn)),
    }


@dataclass(frozen=True)
class Validation:
    threshold: float
    recall: float
    fpr: float
    auroc: float


def choose_threshold(labels: np.ndarray, scores: np.ndarray, limit: float) -> float:
    if not 0 <= limit <= 1:
        raise ValueError("False positive rate must be between zero and one")
    fpr, recall, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    eligible = np.flatnonzero(fpr <= limit)
    best = eligible[np.argmax(recall[eligible])]
    if best == 0:
        return float(np.nextafter(float(scores.max()), np.inf))
    return float(thresholds[best])


def validate(
    name: str,
    estimator: Pipeline,
    x: np.ndarray,
    y: np.ndarray,
    folds: list,
    *,
    original: np.ndarray | None = None,
    limit: float | None = None,
) -> Validation:
    with mlflow.start_run(
        run_name=name, nested=True, experiment_id=mlflow.active_run().info.experiment_id
    ):
        mlflow.log_params({"candidate": name, "alpha": estimator[-1].alpha})
        results = []
        all_labels, all_scores = [], []
        for i, (fit, val) in enumerate(folds, start=1):
            val = val[y[val] >= 0]
            if original is None:
                fit = fit[y[fit] >= 0]
            target = y if original is None else original
            model = clone(estimator).fit(x[fit], target[fit])
            scores = model.predict_proba(x[val])[:, 1]
            all_labels.append(y[val])
            all_scores.append(scores)
            fold = metrics(y[val], scores)
            fold["train_auroc"] = float(roc_auc_score(target[fit], model.decision_function(x[fit])))
            mlflow.log_metrics(fold, step=i)
            results.append(fold)
        labels, scores = np.concatenate(all_labels), np.concatenate(all_scores)
        threshold = 0.5 if limit is None else choose_threshold(labels, scores, limit)
        selected = metrics(labels, scores, threshold)
        aucs = [row["auroc"] for row in results]
        mlflow.log_metrics(
            {
                "cv_auroc": float(np.mean(aucs)),
                "cv_auroc_std": float(np.std(aucs)),
                "cv_train_auroc": float(np.mean([row["train_auroc"] for row in results])),
                "cv_recall": selected["recall"],
                "cv_false_positive_rate": selected["false_positive_rate"],
                "cv_precision": selected["precision"],
                "cv_f1": selected["f1"],
                "cv_average_precision": selected["average_precision"],
                "threshold": threshold,
            }
        )
        log_evaluation(labels, scores, threshold, validation=True)
        return Validation(
            threshold, selected["recall"], selected["false_positive_rate"], float(np.mean(aucs))
        )


def log_evaluation(
    labels: np.ndarray, scores: np.ndarray, threshold: float, *, validation: bool = False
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
        xlabel="Uncalibrated score",
        ylabel="Validation predictions" if validation else "Held-out responses",
    )
    hist.legend()
    mlflow.log_figure(fig, "validation.png" if validation else "held_out.png")


def save_probe(model: Pipeline, metadata: dict) -> None:
    scaler, lr = model.steps[0][1], model.steps[1][1]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "probe.npz"
        np.savez(
            path,
            mean=scaler.mean_,
            scale=scaler.scale_,
            coefficients=lr.coef_[0],
            intercept=lr.intercept_[0],
        )
        mlflow.log_artifact(str(path))
    mlflow.log_dict(metadata, "probe.json")
