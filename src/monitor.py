"""Basic data drift checks between a reference (train) and current dataset.

Implements:
- PSI (Population Stability Index) for numeric features.
- KS-test for numeric features.
- Simple category proportion delta for categorical features.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import stats


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index for a numeric series."""
    ref = reference.dropna().astype(float)
    cur = current.dropna().astype(float)
    if ref.empty or cur.empty:
        return float("nan")
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_perc = ref_counts / max(ref_counts.sum(), 1)
    cur_perc = cur_counts / max(cur_counts.sum(), 1)
    # Avoid division by zero / log(0)
    eps = 1e-6
    ref_perc = np.where(ref_perc == 0, eps, ref_perc)
    cur_perc = np.where(cur_perc == 0, eps, cur_perc)
    return float(np.sum((cur_perc - ref_perc) * np.log(cur_perc / ref_perc)))


def ks_statistic(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    ref = reference.dropna().astype(float)
    cur = current.dropna().astype(float)
    if ref.empty or cur.empty:
        return float("nan"), float("nan")
    stat, pvalue = stats.ks_2samp(ref, cur)
    return float(stat), float(pvalue)


def categorical_drift(reference: pd.Series, current: pd.Series) -> float:
    """Max absolute proportion difference across categories."""
    ref = reference.fillna("__MISSING__").astype(str)
    cur = current.fillna("__MISSING__").astype(str)
    categories = sorted(set(ref.unique()) | set(cur.unique()))
    ref_props = ref.value_counts(normalize=True)
    cur_props = cur.value_counts(normalize=True)
    diffs = [abs(float(cur_props.get(cat, 0.0)) - float(ref_props.get(cat, 0.0))) for cat in categories]
    return float(max(diffs)) if diffs else 0.0


def run_monitor(
    config: dict[str, Any],
    reference_path: str | Path,
    current_path: str | Path,
    psi_threshold: float = 0.2,
    ks_alpha: float = 0.05,
    cat_threshold: float = 0.2,
) -> pd.DataFrame:
    ref = pd.read_csv(reference_path)
    cur = pd.read_csv(current_path)

    rows: list[dict[str, Any]] = []
    for col in config.get("numeric_features", []):
        if col not in ref.columns or col not in cur.columns:
            rows.append({"feature": col, "type": "numeric", "status": "missing", "detail": "column not found"})
            continue
        p = psi(ref[col], cur[col])
        ks_s, ks_p = ks_statistic(ref[col], cur[col])
        flagged = (not np.isnan(p) and p >= psi_threshold) or (not np.isnan(ks_p) and ks_p < ks_alpha)
        rows.append(
            {
                "feature": col,
                "type": "numeric",
                "psi": round(p, 6) if not np.isnan(p) else None,
                "ks_stat": round(ks_s, 6) if not np.isnan(ks_s) else None,
                "ks_pvalue": round(ks_p, 6) if not np.isnan(ks_p) else None,
                "status": "drift" if flagged else "ok",
            }
        )

    for col in config.get("categorical_features", []):
        if col not in ref.columns or col not in cur.columns:
            rows.append({"feature": col, "type": "categorical", "status": "missing", "detail": "column not found"})
            continue
        delta = categorical_drift(ref[col], cur[col])
        rows.append(
            {
                "feature": col,
                "type": "categorical",
                "max_prop_delta": round(delta, 6),
                "status": "drift" if delta >= cat_threshold else "ok",
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check data drift between reference and current data.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--reference", required=True, help="Reference CSV (e.g., training data).")
    parser.add_argument("--current", required=True, help="Current/production CSV to compare.")
    parser.add_argument("--psi-threshold", type=float, default=0.2)
    parser.add_argument("--ks-alpha", type=float, default=0.05)
    parser.add_argument("--cat-threshold", type=float, default=0.2)
    parser.add_argument("--output", default=None, help="Optional path to write drift report CSV.")
    args = parser.parse_args()

    config = load_config(args.config)
    report = run_monitor(
        config,
        args.reference,
        args.current,
        psi_threshold=args.psi_threshold,
        ks_alpha=args.ks_alpha,
        cat_threshold=args.cat_threshold,
    )

    print(report.to_string(index=False))
    n_drift = int((report["status"] == "drift").sum()) if "status" in report else 0
    print(f"\nDrifted features: {n_drift}/{len(report)}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(out, index=False)
        print(f"Report written to {out}")


if __name__ == "__main__":
    main()
