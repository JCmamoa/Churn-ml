"""Train, select, and persist a churn model with cost-aware thresholding."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )


def make_estimator(model_type: str, params: dict[str, Any], random_state: int) -> Any:
    if model_type == "logistic_regression":
        return LogisticRegression(random_state=random_state, **params)
    if model_type == "random_forest":
        return RandomForestClassifier(random_state=random_state, **params)
    raise ValueError(f"Unsupported model type: {model_type}")


def find_optimal_threshold(
    y_true: np.ndarray, y_proba: np.ndarray, cost_fn: float, cost_fp: float
) -> tuple[float, float]:
    """Return (threshold, cost) minimizing expected misclassification cost."""
    thresholds = np.linspace(0.05, 0.95, 91)
    best_threshold = 0.5
    best_cost = float("inf")
    for t in thresholds:
        preds = (y_proba >= t).astype(int)
        fn = int(((preds == 0) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        cost = cost_fn * fn + cost_fp * fp
        if cost < best_cost:
            best_cost = cost
            best_threshold = float(t)
    return best_threshold, best_cost


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "threshold": float(threshold),
    }


def prepare_features(df: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    target = config["target"]
    id_cols = config.get("id_columns", [])
    feature_cols = config["numeric_features"] + config["categorical_features"]
    missing = [c for c in feature_cols + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    X = df[feature_cols].copy()
    y = df[target].astype(int).copy()
    # Drop ID columns only if they were accidentally included (defensive).
    drop_ids = [c for c in id_cols if c in X.columns]
    if drop_ids:
        X = X.drop(columns=drop_ids)
    return X, y


def train(config: dict[str, Any], data_path: str | Path) -> dict[str, Any]:
    df = pd.read_csv(data_path)
    X, y = prepare_features(df, config)

    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X,
        y,
        test_size=config.get("test_size", 0.2),
        random_state=config.get("random_state", 42),
        stratify=y,
    )

    numeric = config["numeric_features"]
    categorical = config["categorical_features"]
    preprocessor = build_preprocessor(numeric, categorical)

    cv = StratifiedKFold(
        n_splits=config.get("cv_folds", 5),
        shuffle=True,
        random_state=config.get("random_state", 42),
    )

    best_name = None
    best_score = -np.inf
    best_oof: np.ndarray | None = None
    results: dict[str, dict[str, float]] = {}

    for name, spec in config["models"].items():
        estimator = make_estimator(spec["type"], spec.get("params", {}), config.get("random_state", 42))
        pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        oof_proba = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        metrics = compute_metrics(y_train.to_numpy(), oof_proba, threshold=0.5)
        results[name] = metrics
        # Select by PR-AUC (robust under class imbalance).
        if metrics["pr_auc"] > best_score:
            best_score = metrics["pr_auc"]
            best_name = name
            best_oof = oof_proba

    assert best_name is not None and best_oof is not None
    threshold, threshold_cost = find_optimal_threshold(
        y_train.to_numpy(),
        best_oof,
        cost_fn=float(config.get("cost_fn", 5.0)),
        cost_fp=float(config.get("cost_fp", 1.0)),
    )

    # Fit best model on full training split.
    best_spec = config["models"][best_name]
    best_estimator = make_estimator(
        best_spec["type"], best_spec.get("params", {}), config.get("random_state", 42)
    )
    best_pipe = Pipeline([("preprocess", clone(preprocessor)), ("model", best_estimator)])
    best_pipe.fit(X_train, y_train)

    holdout_proba = best_pipe.predict_proba(X_holdout)[:, 1]
    holdout_metrics_default = compute_metrics(y_holdout.to_numpy(), holdout_proba, threshold=0.5)
    holdout_metrics_tuned = compute_metrics(y_holdout.to_numpy(), holdout_proba, threshold=threshold)

    return {
        "model_name": best_name,
        "model": best_pipe,
        "threshold": threshold,
        "threshold_cost": threshold_cost,
        "cv_results": results,
        "holdout_default": holdout_metrics_default,
        "holdout_tuned": holdout_metrics_tuned,
        "feature_columns": list(X_train.columns),
    }


def save_artifact(artifact: dict[str, Any], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": artifact["model_name"],
        "model": artifact["model"],
        "threshold": artifact["threshold"],
        "feature_columns": artifact["feature_columns"],
    }
    joblib.dump(payload, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train churn model.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--data", default="data/raw/sample_churn.csv")
    parser.add_argument("--model-out", default="reports/churn_model.joblib")
    args = parser.parse_args()

    config = load_config(args.config)
    artifact = train(config, args.data)
    save_artifact(artifact, args.model_out)

    print(f"Best model: {artifact['model_name']}")
    print(f"Tuned threshold: {artifact['threshold']:.2f} (cost={artifact['threshold_cost']:.1f})")
    print("CV results (OOF, threshold=0.5):")
    for name, m in artifact["cv_results"].items():
        print(
            f"  - {name}: pr_auc={m['pr_auc']:.4f} roc_auc={m['roc_auc']:.4f} "
            f"f1={m['f1']:.4f} recall={m['recall']:.4f}"
        )
    print("Holdout (default 0.50):", {k: round(v, 4) for k, v in artifact["holdout_default"].items()})
    print("Holdout (tuned):", {k: round(v, 4) for k, v in artifact["holdout_tuned"].items()})


if __name__ == "__main__":
    main()
