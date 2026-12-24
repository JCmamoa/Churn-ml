"""Batch inference CLI for churn scoring."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd


RISK_BANDS = [
    (0.0, 0.30, "low"),
    (0.30, 0.60, "medium"),
    (0.60, 1.01, "high"),
]


def risk_band(prob: float) -> str:
    for lo, hi, label in RISK_BANDS:
        if lo <= prob < hi:
            return label
    return "high"


def load_artifact(path: str | Path) -> dict:
    return joblib.load(path)


def predict_batch(
    model_artifact: dict, input_path: str | Path, threshold: float | None = None
) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    model = model_artifact["model"]
    feature_cols = model_artifact.get("feature_columns")
    if feature_cols:
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Input is missing required feature columns: {missing}")
        X = df[feature_cols].copy()
    else:
        # Fallback: let the pipeline select/ignore as configured.
        X = df.copy()

    proba = model.predict_proba(X)[:, 1]
    th = float(threshold if threshold is not None else model_artifact.get("threshold", 0.5))

    out = df.copy()
    out["churn_probability"] = proba
    out["churn_prediction"] = (out["churn_probability"] >= th).astype(int)
    out["risk_band"] = out["churn_probability"].apply(risk_band)
    out["threshold_used"] = th
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score churn risk in batch.")
    parser.add_argument("--model", default="reports/churn_model.joblib")
    parser.add_argument("--input", required=True, help="CSV file with feature columns.")
    parser.add_argument("--output", required=True, help="Where to write scored CSV.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override decision threshold (default: use artifact threshold).",
    )
    args = parser.parse_args()

    artifact = load_artifact(args.model)
    scored = predict_batch(artifact, args.input, threshold=args.threshold)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output, index=False)
    print(f"Wrote {len(scored)} scored rows to {output}")
    print(scored["risk_band"].value_counts().to_dict())


if __name__ == "__main__":
    main()
