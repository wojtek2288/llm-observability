import argparse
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

from probe import dataset
from probe.evaluation import (
    classifier,
    domain_calibration_summary,
    log_calibration_report,
    log_evaluation,
    metrics,
    save_probe,
    split,
    validate,
)
from probe.features import features
from probe.pipeline import (
    ALPHAS,
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    REPEATS,
    evaluate_candidates,
    evaluate_lodo,
    fit_and_predict,
    rank_candidate,
)


def train_deception(examples: list[dataset.Record], args: argparse.Namespace) -> None:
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

    candidates, per_layer_logits, fold_labels = evaluate_candidates(
        x, y, groups, folds, layers, limit
    )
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

    lodo_winner = evaluate_lodo(winner, x, y, groups, train_ids, domains_all)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["dataset", "train"])
    parser.add_argument("--update-manifest", action="store_true")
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
    if args.action == "dataset":
        dataset.build_and_verify(update_manifest=args.update_manifest)
        return
    if not 0 <= args.fpr_margin <= 1:
        parser.error("--fpr-margin must be between 0 and 1")
    if args.revision is None and args.model == DEFAULT_MODEL:
        args.revision = DEFAULT_REVISION
    if not re.fullmatch("[0-9a-f]{40}", args.revision or ""):
        parser.error("Provide --revision with the full Hugging Face model commit")
    if (
        not (dataset.OUTPUT / "train.jsonl").exists()
        or not (dataset.OUTPUT / "test.jsonl").exists()
    ):
        dataset.build_and_verify(update_manifest=False)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("deception-detection")
    examples = dataset.load_dataset()
    with mlflow.start_run(run_name=f"{args.model.split('/')[-1]}-{dataset.VERSION}") as run:
        print(
            f"{mlflow.get_tracking_uri()}/#/experiments/{run.info.experiment_id}/runs/{run.info.run_id}"
        )
        train_deception(examples, args)


if __name__ == "__main__":
    main()
