# Architecture Decision Records

## ADR-001: Recall/F1 over Accuracy as the primary metric

The target is imbalanced (~73% no-churn / ~27% churn, see `notebooks/01_eda.ipynb`). A model that
always predicts "no churn" would score ~73% accuracy while being useless. A missed churner (false
negative) also costs more than a false positive (a retention offer sent to a happy customer) — so
Recall and F1 are reported as the headline metrics, with Accuracy/ROC-AUC/PR-AUC kept for context.

## ADR-002: Logistic Regression baseline before XGBoost

A fast, interpretable baseline is trained first (`src/model/train.py::train_baseline`) so the
tuned model's gain is measurable instead of assumed. See `models/metrics.json` for the actual
baseline-vs-final comparison from the last training run.

## ADR-003: Optuna optimizes CV F1, not accuracy

`tune_xgboost` in `src/model/train.py` runs 5-fold stratified CV and optimizes for F1, consistent
with ADR-001. `scale_pos_weight` is set from the class ratio so the tree splits aren't dominated by
the majority class.

## ADR-004: One serialized sklearn Pipeline, not separate preprocessing + model artifacts

`src/pipeline/features.py::build_feature_pipeline` and `build_preprocessor` are composed with the
classifier into a single `sklearn.pipeline.Pipeline` (`src/model/train.py::build_pipeline`) and
saved as one `models/model.joblib`. The API (`src/api/main.py`) calls `.predict_proba()` directly
on raw, validated JSON input — there is no separate preprocessing step to keep in sync between
training and serving, which is the usual source of train/serve skew.

## ADR-005: SHAP TreeExplainer for explainability, computed offline

`src/model/evaluate.py` computes SHAP values once against a held-out sample and writes static
plots (`docs/shap_summary.png`, `docs/shap_feature_importance.png`) plus a JSON ranking
(`models/shap_top_features.json`). SHAP is not computed on the live `/predict` path — it's a
governance artifact for the README, not a per-request feature, since per-request SHAP would add
meaningful latency for no product value in this portfolio scope.

## ADR-006: Docker + Cloud Run manifest committed, deploy not yet executed

`Dockerfile` and `deploy/cloudrun.yaml` are ready, but the actual `gcloud run deploy` was
deliberately deferred until the local pipeline (train → API → Docker) was fully verified — avoids
debugging model/training issues through a slower deploy → test → redeploy loop. Local
`docker run` is the current verification path (see README "Como rodar localmente").

## ADR-007: Python 3.14 as the dev environment

The only Python available in this environment is 3.14.4 (no other version installed). All core
dependencies (pandas, scikit-learn, xgboost, shap, fastapi) resolved prebuilt `cp314` wheels with
no compilation issues, so there was no reason to install an older interpreter just to match a more
"conventional" version. `Dockerfile` uses the matching `python:3.14-slim` base image.

## ADR-008: Raw dataset and trained model committed to the repo

`data/raw/*.csv` (956 KB) and `models/model.joblib` (648 KB) are small enough to commit directly.
This means `git clone` + `docker build` + `docker run` gets a working `/predict` endpoint with no
retraining step required — important for a recruiter evaluating the repo without wanting to run
the full training pipeline first.


## ADR-009: Calibrate before attaching money to a probability

`scale_pos_weight` (≈2.77) is what lets the model reach recall 0.76, but it shifts the
scores up: on the test set a raw 0.57 corresponds to ~35% observed churn, and the mean
score is 0.388 against a base rate of 0.265. Ranking metrics
(ROC-AUC, PR-AUC, recall at 0.5) don't care; an expected-value calculation does.

`src/model/retention.py` fits an `IsotonicRegression` on 5-fold out-of-fold scores from
the training split — the test set is only used to report (Brier 0.159 →
0.138). The API now returns the calibrated `churn_probability`, keeps the
original `raw_score` and the 0.5 `churn_prediction` for compatibility, and adds a
`retention` block: contact when `p × save_rate × MonthlyCharges × horizon − (contact_cost +
incentive × MonthlyCharges) > 0`.

On the test set that policy contacts 452 customers instead of
540 for +7% campaign value under the placeholder assumptions.

Rejected: `CalibratedClassifierCV(cv=5)` — it replaces the tuned model with a
5-model ensemble; a separate calibrator keeps `model.joblib` (and Project 4, which reuses
it) unchanged. Platt scaling — the reliability curve isn't sigmoid-shaped here.
Not attempted: uplift modelling — no treatment/control data.
