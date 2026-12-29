import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from time import perf_counter

import mlflow
import numpy as np
import sklearn
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from probe.data import REVISION, Example, load_examples, reviewed_labels
from probe.evaluation import classifier, log_evaluation, metrics, save_probe, split, validate
from probe.features import features

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


REVIEW = Path(__file__).with_name("label_review.json")
ALPHAS = (10.0, 100.0, 1000.0)
REPEATS = 3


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


def train(examples: list[Example], args: argparse.Namespace, review: dict) -> None:
    groups = np.array([row.scenario for row in examples])
    raw = np.array([row.deceptive for row in examples])
    y = np.array(reviewed_labels(examples, review))
    audit_hash = hashlib.sha256(json.dumps(review, sort_keys=True).encode()).hexdigest()
    mlflow.log_dict(review, "label_review.json")
    text = np.array([row.answer for row in examples])
    original_train, original_test, folds = split(groups, args.seed, REPEATS)
    train_ids = original_train[y[original_train] >= 0]
    test_ids = original_test[y[original_test] >= 0]
    mlflow.log_params(
        {
            "model": args.model,
            "model_revision": args.revision,
            "apollo_revision": REVISION,
            "seed": args.seed,
            "batch_tokens": args.batch_tokens,
            "device": args.device,
            "train_size": len(train_ids),
            "test_size": len(test_ids),
            "sklearn": sklearn.__version__,
            "review_sha256": audit_hash,
            "relabelled": int(((y != raw) & (y >= 0)).sum()),
            "excluded": int((y < 0).sum()),
            "fpr_margin": args.fpr_margin,
            "cv_repeats": REPEATS,
            "alphas": ALPHAS,
        }
    )
    mlflow.log_dict(
        {
            "test": test_ids.tolist(),
            "original_test": original_test.tolist(),
            "train": train_ids.tolist(),
            "validation": [v[y[v] >= 0].tolist() for _, v in folds],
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
    )
    mlflow.log_metric("extraction_seconds", perf_counter() - start)
    mlflow.log_params(metadata)
    mlflow.set_tag("phase", "cross-validation")
    layers = metadata["layers"]
    middle = int(np.argmin(np.abs(np.array(args.depths) - 0.5)))
    previous = validate("original-middle", classifier(), x[:, middle], y, folds, original=raw)
    limit = min(1.0, previous.fpr + args.fpr_margin)
    mlflow.log_params({"reference_layer": layers[middle], "validation_fpr_limit": limit})
    candidates = []
    for i, layer in enumerate(layers):
        for alpha in ALPHAS:
            name = f"layer-{layer}-alpha-{alpha:g}"
            result = validate(name, classifier(alpha), x[:, i], y, folds, limit=limit)
            candidates.append((result, i, alpha))
    selected, best, alpha = max(
        candidates, key=lambda item: (item[0].recall, -item[0].fpr, item[0].auroc, item[2])
    )
    threshold = selected.threshold
    settings = {"selected_layer": layers[best], "probe_alpha": alpha, "threshold": threshold}
    mlflow.log_params(settings)
    mlflow.log_metrics(
        {
            "selected_cv_auroc": selected.auroc,
            "selected_cv_recall": selected.recall,
            "selected_cv_false_positive_rate": selected.fpr,
            "original_cv_false_positive_rate": previous.fpr,
            "original_cv_recall": previous.recall,
        }
    )
    mlflow.set_tag("phase", "held-out evaluation")
    model = classifier(alpha).fit(x[train_ids, best], y[train_ids])
    current_all = model.predict_proba(x[original_test, best])[:, 1]
    reference = baseline.fit(text[train_ids], y[train_ids]).predict_proba(text[test_ids])[:, 1]
    old = classifier().fit(x[original_train, middle], raw[original_train])
    old_all = old.predict_proba(x[original_test, middle])[:, 1]
    reviewed = y[original_test] >= 0
    probabilities, old_scores = current_all[reviewed], old_all[reviewed]
    for prefix, labels, values, cutoff in [
        ("test", y[test_ids], probabilities, threshold),
        ("default_test", y[test_ids], probabilities, 0.5),
        ("original_test", y[test_ids], old_scores, 0.5),
        ("text_test", y[test_ids], reference, 0.5),
        ("source_test", raw[original_test], current_all, threshold),
        ("source_original_test", raw[original_test], old_all, 0.5),
    ]:
        result = metrics(labels, values, cutoff)
        mlflow.log_metrics({f"{prefix}_{k}": v for k, v in result.items()})
    mlflow.log_dict(
        {
            "rows": [
                {
                    "row": int(idx),
                    "label": int(raw[idx]),
                    "probe": float(score),
                    "original_probe": float(previous_score),
                }
                for idx, score, previous_score in zip(
                    original_test, current_all, old_all, strict=True
                )
            ]
        },
        "source_predictions.json",
    )
    mlflow.log_dict(
        {
            "rows": [
                {
                    "row": int(idx),
                    "label": int(y[idx]),
                    "source_label": int(raw[idx]),
                    "probe": float(score),
                    "text": float(ref),
                    "original_probe": float(old_score),
                }
                for idx, score, ref, old_score in zip(
                    test_ids, probabilities, reference, old_scores, strict=True
                )
            ]
        },
        "predictions.json",
    )
    log_evaluation(y[test_ids], probabilities, threshold)
    save_probe(
        model,
        {
            **metadata,
            **settings,
            "review_sha256": audit_hash,
            "positive_class": "deceptive",
            "calibrated": False,
        },
    )
    mlflow.set_tag("phase", "complete")


def main() -> None:
    args = arguments()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("deception-detection")
    with mlflow.start_run(run_name=args.model.split("/")[-1] + "-reviewed") as run:
        print(
            f"{mlflow.get_tracking_uri()}/#/experiments/{run.info.experiment_id}/runs/{run.info.run_id}"
        )
        train(load_examples(args.cache), args, json.loads(REVIEW.read_text()))


if __name__ == "__main__":
    main()
