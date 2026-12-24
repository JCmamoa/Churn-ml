# Metrics Report

This file is updated after running training/evaluation.

## How to regenerate

```bash
python scripts/make_sample_data.py --output data/raw/sample_churn.csv --n-rows 800
python -m src.train --config configs/train.yaml --data data/raw/sample_churn.csv --model-out reports/churn_model.joblib
python -m src.evaluate --config configs/train.yaml --data data/raw/sample_churn.csv --model reports/churn_model.joblib
```

## Model selection (cross-validation, out-of-fold)

| Model | PR-AUC | ROC-AUC | F1 (0.50) | Recall (0.50) |
|---|---:|---:|---:|---:|
| (run training to populate) | - | - | - | - |

## Holdout evaluation

| Setting | Threshold | PR-AUC | ROC-AUC | Precision | Recall | F1 | Business cost (FN=5, FP=1) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default | 0.50 | - | - | - | - | - | - |
| Cost-tuned | (tuned) | - | - | - | - | - | - |

## Notes
- Threshold is selected by minimizing `cost_fn * FN + cost_fp * FP` on out-of-fold predictions.
- Report real-data results here when running on production-like datasets (do not commit sensitive data).
