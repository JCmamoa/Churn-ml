"""Unit tests for preprocessing, pipeline assembly, and thresholding."""

import numpy as np
import pandas as pd

from src.train import (
    build_preprocessor,
    compute_metrics,
    find_optimal_threshold,
    make_estimator,
)


def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tenure_months": [1, 12, 24, 48, None],
            "monthly_charges": [80.0, 60.0, 100.0, 40.0, 70.0],
            "total_charges": [80.0, 720.0, 2400.0, 1920.0, None],
            "support_tickets": [3, 0, 1, 2, None],
            "contract_months": [1, 12, 24, 24, 1],
            "plan_type": ["basic", "standard", "premium", "standard", None],
            "payment_method": ["boleto", "pix", "credit_card", "bank_transfer", "pix"],
            "region": ["southeast", "south", "northeast", "midwest", "north"],
        }
    )


def test_build_preprocessor_fit_transform():
    df = sample_df()
    numeric = ["tenure_months", "monthly_charges", "total_charges", "support_tickets", "contract_months"]
    categorical = ["plan_type", "payment_method", "region"]
    pre = build_preprocessor(numeric, categorical)
    Xt = pre.fit_transform(df)
    # All rows preserved, no NaNs after imputation/encoding.
    assert Xt.shape[0] == len(df)
    assert np.isfinite(Xt.toarray() if hasattr(Xt, "toarray") else Xt).all()


def test_make_estimator_supported_types():
    lr = make_estimator("logistic_regression", {"max_iter": 100}, random_state=42)
    rf = make_estimator("random_forest", {"n_estimators": 10}, random_state=42)
    assert lr.random_state == 42
    assert rf.random_state == 42


def test_find_optimal_threshold_prefers_recall_when_fn_costly():
    # Construct probabilities where positives sit around 0.3-0.4.
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.15, 0.25, 0.2, 0.35, 0.4, 0.45, 0.8, 0.9])
    # When FN is very expensive, threshold should be <= 0.5 to catch positives.
    t_high_fn, _ = find_optimal_threshold(y_true, y_proba, cost_fn=10.0, cost_fp=1.0)
    t_balanced, _ = find_optimal_threshold(y_true, y_proba, cost_fn=1.0, cost_fp=1.0)
    assert 0.05 <= t_high_fn <= 0.95
    assert 0.05 <= t_balanced <= 0.95
    assert t_high_fn <= t_balanced


def test_compute_metrics_keys():
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.4, 0.6, 0.9])
    metrics = compute_metrics(y_true, y_proba, threshold=0.5)
    assert set(metrics.keys()) == {"roc_auc", "pr_auc", "f1", "precision", "recall", "threshold"}
    assert metrics["recall"] == 1.0
    assert metrics["threshold"] == 0.5
