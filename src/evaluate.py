"""Evaluate a persisted churn model on a dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_artifact(path: str | Path) -> dict[str, Any]:
    return joblib.load(path)


def evaluate(
    config: dict[str, Any], data_path: str | Path, artifact: dict[str, Any]
) -> dict[str, Any]:
    df = pd.read_csv(data_path)
    target = config["target"]
    feature_cols = config["numeric_features"] + config["categorical_features"]
    X = df[feature_cols].copy()
    y = df[target].astype(int).to_numpy()

    # Use same split logic as training to evaluate on the holdout partition.
    _, X_holdout, _, y_holdout = train_test_split(
        X,
        y,
        test_size=config.get("test_size", 0.2),
        random_state=config.get("random_state", 42),
        stratify=y,
    )

    model = artifact["model"]
    tuned_threshold = float(artifact.get("threshold", 0.5))
    y_proba = model.predict_proba(X_holdout)[:, 1]

    def summarize(threshold: float) -> dict[str, Any]:
        preds = (y_proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_holdout, preds, labels=[0, 1]).ravel()
        cost = float(config.get("cost_fn", 5.0)) * fn + float(config.get("cost_fp", 1.0)) * fp
        return {
            "threshold": threshold,
            "roc_auc": float(roc_auc_score(y_holdout, y_proba)),
            "pr_auc": float(average_precision_score(y_holdout, y_proba)),
            "f1": float(f1_score(y_holdout, preds, zero_division=0)),
            "precision": float(precision_score(y_holdout, preds, zero_division=0)),
            "recall": float(recall_score(y_holdout, preds, zero_division=0)),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "business_cost": cost,
        }

    default_metrics = summarize(0.5)
    tuned_metrics = summarize(tuned_threshold)

    report_default = classification_report(
        y_holdout, (y_proba >= 0.5).astype(int), digits=4, zero_division=0
    )
    report_tuned = classification_report(
        y_holdout, (y_proba >= tuned_threshold).astype(int), digits=4, zero_division=0
    )

    return {
        "model_name": artifact.get("model_name", "unknown"),
        "default": default_metrics,
        "tuned": tuned_metrics,
        "report_default": report_default,
        "report_tuned": report_tuned,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate churn model.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--data", default="data/raw/sample_churn.csv")
    parser.add_argument("--model", default="reports/churn_model.joblib")
    args = parser.parse_args()

    config = load_config(args.config)
    artifact = load_artifact(args.model)
    result = evaluate(config, args.data, artifact)

    print(f"Model: {result['model_name']}")
    print("\n== Default threshold (0.50) ==")
    for k, v in result["default"].items():
        print(f"{k}: {v}")
    print(result["report_default"])

    print(f"== Tuned threshold ({result['tuned']['threshold']:.2f}) ==")
    for k, v in result["tuned"].items():
        print(f"{k}: {v}")
    print(result["report_tuned"])


if __name__ == "__main__":
    main()
