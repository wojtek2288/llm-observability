import argparse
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

from probe.data import REVISION, Example, load_examples
from probe.evaluation import classifier, log_evaluation, metrics, save_probe, split, validate
from probe.features import features

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--depths", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-tokens", type=int, default=1536)
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/llm-observability/probes"
    )
    args = parser.parse_args()
    if args.revision is None and args.model == DEFAULT_MODEL:
        args.revision = DEFAULT_REVISION
    if not re.fullmatch("[0-9a-f]{40}", args.revision or ""):
        parser.error("Provide --revision with the full Hugging Face model commit")
    return args


def train(examples: list[Example], args: argparse.Namespace) -> None:
    groups = np.array([row.scenario for row in examples])
    y = np.array([row.deceptive for row in examples])
    text = np.array([row.answer for row in examples])
    train_ids, test_ids, folds = split(groups, args.seed)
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
            "probe_alpha": classifier()[-1].alpha,
        }
    )
    mlflow.log_dict(
        {"test": test_ids.tolist(), "validation": [v.tolist() for _, v in folds]}, "splits.json"
    )
    mlflow.set_tag("phase", "text baseline")
    baseline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
    mlflow.log_metric("text_cv_auroc", validate("text-baseline", baseline, text, y, folds))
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
    scores = [
        validate(f"layer-{layer}", classifier(), x[:, i], y, folds)
        for i, layer in enumerate(layers)
    ]
    best = int(np.argmax(scores))
    mlflow.log_param("selected_layer", layers[best])
    mlflow.log_metric("selected_cv_auroc", scores[best])
    mlflow.set_tag("phase", "held-out evaluation")
    model = classifier().fit(x[train_ids, best], y[train_ids])
    probabilities = model.predict_proba(x[test_ids, best])[:, 1]
    reference = baseline.fit(text[train_ids], y[train_ids]).predict_proba(text[test_ids])[:, 1]
    for prefix, values in [("test", probabilities), ("text_test", reference)]:
        result = metrics(y[test_ids], values)
        mlflow.log_metrics({f"{prefix}_{k}": v for k, v in result.items()})
    mlflow.log_dict(
        {
            "rows": [
                {"row": int(idx), "label": int(y[idx]), "probe": float(score), "text": float(ref)}
                for idx, score, ref in zip(test_ids, probabilities, reference, strict=True)
            ]
        },
        "predictions.json",
    )
    log_evaluation(y[test_ids], probabilities)
    save_probe(
        model,
        {
            **metadata,
            "selected_layer": layers[best],
            "positive_class": "deceptive",
            "calibrated": False,
        },
    )
    mlflow.set_tag("phase", "complete")


def main() -> None:
    args = arguments()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("deception-detection")
    with mlflow.start_run(run_name=args.model.split("/")[-1]) as run:
        print(
            f"{mlflow.get_tracking_uri()}/#/experiments/{run.info.experiment_id}/runs/{run.info.run_id}"
        )
        train(load_examples(args.cache), args)


if __name__ == "__main__":
    main()
