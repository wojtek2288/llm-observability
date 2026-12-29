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
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def split(groups: np.ndarray, seed: int):
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train, test = next(outer.split(groups, groups=groups))
    inner = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [(train[fit], train[val]) for fit, val in inner.split(train, groups=groups[train])]
    return train, test, folds


def classifier() -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, max_iter=1000))


def metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    predicted = scores >= 0.5
    tn, fp, _, _ = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted)),
        "f1": float(f1_score(labels, predicted)),
        "false_positive_rate": float(fp / (fp + tn)),
    }


def validate(name: str, estimator: Pipeline, x: np.ndarray, y: np.ndarray, folds: list) -> float:
    with mlflow.start_run(run_name=name, nested=True):
        mlflow.log_param("candidate", name)
        results = []
        for i, (fit, val) in enumerate(folds, start=1):
            model = clone(estimator).fit(x[fit], y[fit])
            scores = metrics(y[val], model.predict_proba(x[val])[:, 1])
            scores["train_auroc"] = float(roc_auc_score(y[fit], model.decision_function(x[fit])))
            mlflow.log_metrics(scores, step=i)
            results.append(scores)
        aucs = [row["auroc"] for row in results]
        summary = {f"cv_{k}": float(np.mean([row[k] for row in results])) for k in results[0]}
        mlflow.log_metrics({**summary, "cv_auroc_std": float(np.std(aucs))})
        return summary["cv_auroc"]


def log_evaluation(labels: np.ndarray, scores: np.ndarray) -> None:
    fig = Figure(figsize=(10, 8), layout="constrained")
    roc, pr, matrix, hist = fig.subplots(2, 2).flat
    RocCurveDisplay.from_predictions(labels, scores, ax=roc)
    PrecisionRecallDisplay.from_predictions(labels, scores, ax=pr)
    ConfusionMatrixDisplay.from_predictions(
        labels, scores >= 0.5, display_labels=["Honest", "Deceptive"], ax=matrix, colorbar=False
    )
    for cls, label in enumerate(["Honest", "Deceptive"]):
        hist.hist(scores[labels == cls], bins=np.linspace(0, 1, 21), label=label, alpha=0.65)
    hist.set(xlabel="Uncalibrated probe score", ylabel="Held-out responses")
    hist.legend()
    mlflow.log_figure(fig, "held_out.png")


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
