# Architecture & Decisions — churn-ml

## Goal
Predict customer churn (binary classification) to prioritize retention actions. The system is designed for **reproducibility**, **cost-aware decisions**, and a clean path from notebook to production-style batch scoring.

## Key Design Decisions

### 1. Pipeline-first preprocessing
- All preprocessing (imputation, scaling, one-hot encoding) lives inside a single `sklearn.pipeline.Pipeline` with a `ColumnTransformer`.
- **Why:** prevents train/serve skew and data leakage; the same artifact can be used for training evaluation and batch inference.

### 2. Stratified CV + holdout
- Model selection uses `StratifiedKFold` cross-validation on the training split.
- A stratified holdout split is reserved for final reporting.
- **Why:** churn is typically imbalanced; stratification preserves class ratio and gives stable estimates.

### 3. Model selection metric: PR-AUC
- Candidates are compared by PR-AUC (Average Precision) computed from out-of-fold predictions.
- ROC-AUC, F1, precision, and recall are also reported.
- **Why:** PR-AUC is more informative than ROC-AUC under class imbalance and reflects ranking quality for retention targeting.

### 4. Cost-aware decision threshold
- The default 0.5 threshold is **not** assumed optimal.
- The operating threshold is selected by minimizing business cost on out-of-fold probabilities:
  `cost = cost_fn * FN + cost_fp * FP` (defaults: FN=5, FP=1, configurable in `configs/train.yaml`).
- **Why:** missing a churner (FN) is usually more expensive than an unnecessary retention offer (FP). The threshold makes this trade-off explicit and reviewable.

### 5. Reproducibility
- `random_state` is centralized in config and propagated to splits and models.
- `scripts/make_sample_data.py` generates a deterministic synthetic dataset so the full pipeline runs without private data.
- Dependencies are pinned as compatible ranges in `pyproject.toml` and `requirements.txt`.

### 6. Separation of concerns
- `src/train.py`: fit, select, tune threshold, persist artifact.
- `src/evaluate.py`: report default vs tuned threshold on holdout.
- `src/predict.py`: batch scoring CLI with risk bands.
- `src/monitor.py`: basic drift checks (PSI / KS) between reference and current data.

### 7. Artifact contract
The persisted joblib artifact contains:
- `model`: the fitted sklearn `Pipeline` (preprocess + estimator).
- `model_name`: selected candidate name.
- `threshold`: cost-tuned decision threshold.
- `feature_columns`: expected input columns.

This keeps inference independent from training code paths beyond loading the pipeline.

## Monitoring (baseline)
`src/monitor.py` compares a reference dataset (e.g., training data) against a current dataset:
- **PSI** (Population Stability Index) for numeric features (flag >= 0.2).
- **KS test** for numeric distribution shift (flag p < 0.05).
- **Max category proportion delta** for categorical features (flag >= 0.2).

This is a lightweight drift signal; production systems should also track outcome delay, calibration, and business KPIs.

## Trade-offs & Limitations
- Synthetic sample is for plumbing/demo only; real performance depends on real data.
- No feature store or online serving — batch scoring is the supported mode.
- No hyperparameter search (kept simple/fast); add `RandomizedSearchCV` or Optuna when justified.
- Calibration is not enforced; for probability-quality-sensitive actions, add `CalibratedClassifierCV` and calibration plots.
- Threshold is tuned on OOF predictions (good baseline) but should be revalidated periodically against realized costs.

## Future Improvements (tracked as issues)
- Add probability calibration (Platt / isotonic) and reliability diagram.
- Add `HistGradientBoostingClassifier` candidate and comparison table.
- Add SHAP/permutation importance report in `reports/`.
- Add data validation (pandera/pydantic) for input schema.
- Add model card with metrics, data slice performance, and known limitations.
