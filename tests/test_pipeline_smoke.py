"""End-to-end smoke test: generate data -> train -> evaluate -> predict."""

from pathlib import Path

import joblib
import pandas as pd

from scripts.make_sample_data import make_sample_data
from src.evaluate import evaluate
from src.predict import predict_batch
from src.train import load_config, save_artifact, train


def test_smoke_pipeline(tmp_path: Path):
    # 1. Generate deterministic synthetic data
    df = make_sample_data(n_rows=300, random_state=42)
    data_path = tmp_path / "sample.csv"
    df.to_csv(data_path, index=False)
    assert data_path.exists()
    assert "churn" in df.columns

    # 2. Train
    config = load_config("configs/train.yaml")
    # Shrink models for test speed
    config["cv_folds"] = 3
    config["models"] = {
        "logistic_regression": {
            "type": "logistic_regression",
            "params": {"C": 1.0, "max_iter": 200, "class_weight": "balanced"},
        }
    }
    artifact = train(config, data_path)
    assert "model" in artifact
    assert 0.0 < artifact["threshold"] < 1.0
    assert "holdout_tuned" in artifact

    # 3. Persist and reload
    model_path = tmp_path / "model.joblib"
    save_artifact(artifact, model_path)
    loaded = joblib.load(model_path)
    assert loaded["model_name"] == artifact["model_name"]
    assert "model" in loaded

    # 4. Evaluate
    result = evaluate(config, data_path, loaded)
    assert "default" in result
    assert "tuned" in result
    assert 0.0 <= result["tuned"]["roc_auc"] <= 1.0

    # 5. Predict batch
    scored = predict_batch(loaded, data_path)
    assert len(scored) == len(df)
    assert {"churn_probability", "churn_prediction", "risk_band", "threshold_used"}.issubset(
        scored.columns
    )
    assert scored["churn_probability"].between(0, 1).all()
    assert set(scored["risk_band"].unique()).issubset({"low", "medium", "high"})
