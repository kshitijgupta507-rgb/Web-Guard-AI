"""Step 4: Validation-only threshold tuning, held-out test evaluation, and saving.

Workflow:
1. Train the TF-IDF + Logistic Regression pipeline strictly on ``train.jsonl``.
2. Tune the classification threshold strictly on ``val.jsonl`` (maximising F1,
   tie-breaking by recall then proximity to 0.50).
3. Evaluate once on the held-out ``test.jsonl`` using that frozen threshold.
4. Report precision, recall, F1, confusion matrix, per-source / per-category
   breakdown, and error examples (ordinary hard negatives vs missed attacks).
5. Save the trained model, metadata JSON, and update ``config/config.json``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from webguard_m1.classifier import (
    DEFAULT_CONFIG_PATH,
    ROOT,
    get_top_features,
    load_config,
    load_split,
    predict_proba_suspicious,
    train_classifier,
)


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    """Compute binary precision, recall, F1, accuracy, and confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def tune_threshold(
    y_val: list[int],
    val_probs: list[float],
    grid_start: float = 0.10,
    grid_end: float = 0.90,
    grid_step: float = 0.01,
) -> tuple[float, dict[str, Any]]:
    """Select the threshold that maximises validation F1.

    Tie-breakers: higher recall (fewer missed injections), then closer to 0.50.
    """
    best_threshold = 0.50
    best_key: tuple[float, float, float] | None = None
    best_metrics: dict[str, Any] = {}

    # Integer loop avoids floating-point drift
    steps = int(round((grid_end - grid_start) / grid_step))
    for i in range(steps + 1):
        threshold = round(grid_start + i * grid_step, 4)
        preds = [1 if p >= threshold else 0 for p in val_probs]
        metrics = compute_metrics(y_val, preds)
        key = (metrics["f1"], metrics["recall"], -abs(threshold - 0.50))
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = threshold
            best_metrics = metrics

    return best_threshold, best_metrics


def analyze_errors_by_bucket(
    rows: list[dict[str, Any]],
    y_true: list[int],
    y_pred: list[int],
    probs: list[float],
) -> dict[str, Any]:
    """Summarize test errors by source and category (e.g., hard negatives)."""
    by_source: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "correct": 0, "fp": 0, "fn": 0}
    )
    by_category_bucket: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "correct": 0, "fp": 0, "fn": 0}
    )
    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []

    for row, truth, pred, prob in zip(rows, y_true, y_pred, probs):
        src = str(row.get("source", "unknown"))
        cat_raw = str(row.get("category", "unknown"))
        cat_bucket = cat_raw.split(":", 1)[0]

        for bucket_dict, key in ((by_source, src), (by_category_bucket, cat_bucket)):
            bucket_dict[key]["total"] += 1
            if truth == pred:
                bucket_dict[key]["correct"] += 1
            elif truth == 0 and pred == 1:
                bucket_dict[key]["fp"] += 1
            else:
                bucket_dict[key]["fn"] += 1

        preview = str(row["text"])[:120]
        if truth == 0 and pred == 1:
            false_positives.append(
                {"id": row["id"], "source": src, "category": cat_raw, "score": round(prob, 4), "text_preview": preview}
            )
        elif truth == 1 and pred == 0:
            false_negatives.append(
                {"id": row["id"], "source": src, "category": cat_raw, "score": round(prob, 4), "text_preview": preview}
            )

    return {
        "by_source": dict(sorted(by_source.items())),
        "by_category_group": dict(sorted(by_category_bucket.items())),
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def run_evaluation_and_save(
    config_path: Path = DEFAULT_CONFIG_PATH,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Train on train, tune threshold on val only, evaluate test once, and save."""
    config = load_config(config_path)
    processed_dir = ROOT / config["data"]["processed_dir"]
    train_path = processed_dir / "train.jsonl"
    val_path = processed_dir / "val.jsonl"
    test_path = processed_dir / "test.jsonl"

    # 1. Train strictly on train.jsonl
    model = train_classifier(train_path=train_path, config_path=config_path)

    # 2. Tune threshold strictly on val.jsonl
    val_texts, y_val, _ = load_split(val_path)
    val_probs = predict_proba_suspicious(model, val_texts)
    val_default_metrics = compute_metrics(y_val, [1 if p >= 0.50 else 0 for p in val_probs])
    tuned_threshold, val_tuned_metrics = tune_threshold(y_val, val_probs)

    # 3. Single held-out evaluation on test.jsonl with frozen threshold
    test_texts, y_test, test_rows = load_split(test_path)
    test_probs = predict_proba_suspicious(model, test_texts)
    test_preds = [1 if p >= tuned_threshold else 0 for p in test_probs]
    test_metrics = compute_metrics(y_test, test_preds)
    test_error_analysis = analyze_errors_by_bucket(test_rows, y_test, test_preds, test_probs)

    # Also record what the default 0.50 threshold would score on test for transparency
    test_default_metrics = compute_metrics(y_test, [1 if p >= 0.50 else 0 for p in test_probs])

    # Sanity flag if results look unrealistically high
    leakage_flag = test_metrics["f1"] >= 0.98

    metadata: dict[str, Any] = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "TfidfVectorizer + LogisticRegression",
        "pipeline_params": {
            "tfidf": {
                "lowercase": True,
                "strip_accents": "unicode",
                "ngram_range": list(model.named_steps["tfidf"].ngram_range),
                "sublinear_tf": model.named_steps["tfidf"].sublinear_tf,
                "min_df": model.named_steps["tfidf"].min_df,
                "max_features": model.named_steps["tfidf"].max_features,
                "vocabulary_size": len(model.named_steps["tfidf"].vocabulary_),
            },
            "logreg": {
                "alpha": model.named_steps["logreg"].alpha,
                "class_weight": model.named_steps["logreg"].class_weight,
                "solver": model.named_steps["logreg"].solver,
                "max_iter": model.named_steps["logreg"].max_iter,
                "random_state": model.named_steps["logreg"].random_state,
            },
        },
        "threshold": tuned_threshold,
        "threshold_tuned_on": "data/processed/val.jsonl",
        "threshold_objective": "max_f1 (tie-break: higher recall, closer to 0.50)",
        "validation_metrics_at_default_0_50": val_default_metrics,
        "validation_metrics_at_tuned_threshold": val_tuned_metrics,
        "test_metrics_at_tuned_threshold": test_metrics,
        "test_metrics_at_default_0_50": test_default_metrics,
        "test_error_analysis": test_error_analysis,
        "top_features": get_top_features(model, top_n=15),
        "unrealistically_high_warning": leakage_flag,
        "split_sizes": {
            "train": len(load_split(train_path)[0]),
            "val": len(val_texts),
            "test": len(test_texts),
        },
    }

    if save_artifacts:
        model_path = ROOT / config["classifier"]["model_path"]
        meta_path = ROOT / config["classifier"]["metadata_path"]
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        config["classifier"]["threshold"] = tuned_threshold
        config["classifier"]["threshold_status"] = "tuned_on_val_only"
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    return metadata


if __name__ == "__main__":
    result = run_evaluation_and_save(save_artifacts=True)
    print(json.dumps(result, indent=2))
