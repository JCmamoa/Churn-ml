"""Generate a deterministic synthetic churn dataset for local tests and demos.

The data is intentionally small, tabular, and free of PII.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_sample_data(n_rows: int = 800, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    customer_id = [f"C{str(i).zfill(5)}" for i in range(1, n_rows + 1)]
    tenure_months = rng.integers(1, 72, size=n_rows)
    monthly_charges = np.round(rng.normal(70, 25, size=n_rows).clip(15, 160), 2)
    total_charges = np.round(monthly_charges * tenure_months * rng.uniform(0.85, 1.05, size=n_rows), 2)
    support_tickets = rng.poisson(1.2, size=n_rows).clip(0, 10)
    contract_months = rng.choice([1, 12, 24], size=n_rows, p=[0.5, 0.3, 0.2])

    plan_type = rng.choice(["basic", "standard", "premium"], size=n_rows, p=[0.45, 0.35, 0.2])
    payment_method = rng.choice(["credit_card", "bank_transfer", "pix", "boleto"], size=n_rows)
    region = rng.choice(["southeast", "south", "northeast", "midwest", "north"], size=n_rows)

    # Latent churn propensity (log-odds) with realistic signals.
    logit = (
        -1.2
        + 0.015 * (monthly_charges - 70)
        - 0.03 * (tenure_months - 24)
        + 0.25 * support_tickets
        - 0.6 * (contract_months == 24).astype(float)
        - 0.25 * (contract_months == 12).astype(float)
        + 0.4 * (plan_type == "basic").astype(float)
        - 0.2 * (plan_type == "premium").astype(float)
        + 0.15 * (payment_method == "boleto").astype(float)
        + rng.normal(0, 0.4, size=n_rows)
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = (rng.random(n_rows) < prob).astype(int)

    # Inject a small amount of missingness to exercise imputers.
    for col, rate in [("total_charges", 0.01), ("payment_method", 0.01), ("support_tickets", 0.005)]:
        mask = rng.random(n_rows) < rate
        if col == "payment_method":
            vals = payment_method.astype(object)
            vals[mask] = None
            payment_method = vals
        elif col == "total_charges":
            total_charges = total_charges.astype(float)
            total_charges[mask] = np.nan
        else:
            support_tickets = support_tickets.astype(float)
            support_tickets[mask] = np.nan

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets": support_tickets,
            "contract_months": contract_months,
            "plan_type": plan_type,
            "payment_method": payment_method,
            "region": region,
            "churn": churn,
        }
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic churn sample data.")
    parser.add_argument("--output", default="data/raw/sample_churn.csv")
    parser.add_argument("--n-rows", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = make_sample_data(n_rows=args.n_rows, random_state=args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    churn_rate = df["churn"].mean()
    print(f"Wrote {len(df)} rows to {output} (churn_rate={churn_rate:.3f})")


if __name__ == "__main__":
    main()
