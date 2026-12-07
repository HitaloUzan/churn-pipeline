# Churn Prediction Pipeline

An end-to-end ML pipeline that predicts which telecom customers are about to churn, wrapped in a
production-style FastAPI service. Part of a 5-project portfolio demonstrating the same
ingest → clean → model → API → deploy workflow used in production analytics work.

## 1. Business problem

Telecom companies lose revenue every time a customer cancels, and retention campaigns (discounts,
outreach calls) are only cost-effective if they're targeted at customers who are actually at risk.
This project predicts, for each customer, the probability that they will churn — so a retention
team can prioritize who to contact instead of guessing. Missing an at-risk customer (a false
negative) is more costly than over-targeting a happy one, so the model is optimized for **recall**,
not raw accuracy.

## 2. Architecture

```mermaid
flowchart LR
    A[Raw CSV\nTelco Customer Churn] --> B[Clean & feature engineer\nsrc/pipeline/]
    B --> C[Train: Logistic Regression baseline\n+ Optuna-tuned XGBoost\nsrc/model/train.py]
    C --> D[SHAP explainability\nsrc/model/evaluate.py]
    C --> E[Serialized sklearn Pipeline\nmodels/model.joblib]
    E --> F[FastAPI\n/predict /health /metrics]
    F --> G[Docker]
    G --> H[Cloud Run\n(manifest ready, not yet deployed)]
```

Both preprocessing and the model are one serialized `sklearn.Pipeline` (see
[`docs/decisions.md`](docs/decisions.md), ADR-004) — the API never re-implements
feature engineering, which is the usual source of train/serve skew.

## 3. Stack and why

| Tool | Why |
|---|---|
| **pandas / scikit-learn** | Dataset is 7K rows — no need for Spark; a single `ColumnTransformer` + `Pipeline` is enough and keeps train/serve in sync. |
| **XGBoost + Optuna** | Gradient boosting handles the mixed categorical/numeric features better than linear baselines; Optuna tunes against CV F1 (30 trials, 5-fold stratified). |
| **SHAP** | Governance/explainability — every churn score can be traced back to which features drove it. |
| **FastAPI + Pydantic** | Input validation (rejects invalid categories, negative tenure) happens at the schema level, before the model ever sees bad data. |
| **Docker (multi-stage)** | Slim runtime image — build tools stay in the builder stage, final image only ships the venv + app code + model artifact. |
| **GitHub Actions** | Lint (ruff) → test (pytest) → Docker build on every push, so a broken pipeline never reaches `main` silently. |

## 4. Results

From the last training run (`models/metrics.json`, 5,634 train / 1,409 test rows, 26.5% churn rate
in the test set):

| Model | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.783 | 0.614 | 0.842 | 0.633 |
| **XGBoost (Optuna-tuned)** | 0.762 | **0.624** | **0.842** | **0.656** |

Confusion matrix (XGBoost, test set): 780 TN / 255 FP / 89 FN / 285 TP.

| Who the model surfaces | Recall vs. precision by threshold |
|---|---|
| ![](docs/figures/churn_gain.png) | ![](docs/figures/churn_threshold.png) |

Contacting the riskiest **20%** of customers reaches **51%** of churners; **40%** reaches **79%**.

**From score to decision (ADR-009).** `scale_pos_weight` buys recall but inflates the
scores: the mean raw score on the test set is 0.388 for a churn rate of
0.265. An isotonic calibrator fitted on 5-fold out-of-fold scores (training split
only) brings it to 0.271 and cuts the Brier score from 0.159 to
0.138. With calibrated probabilities, `/predict` can attach an expected value
to a retention offer and recommend contacting only when it is positive:

![Calibration and retention value](docs/figures/churn_retention.png)

| Policy (test set, placeholder business assumptions) | Contacts | Campaign value |
|---|---|---|
| Contact everyone | 1409 | -15,702 |
| Raw score ≥ 0.5 (before) | 540 | 20,719 |
| **Expected value > 0** | **452** | **22,208** |
| Oracle (churners only) | 374 | 52,560 |

Assumptions (`models/retention_policy.json`, echoed in every API response): the offer
retains 25% of contacted would-be churners, a saved customer is worth 12 months of fee,
each contact costs 5 plus one month of fee as incentive.

**API latency**, measured against the local server with 100 sequential requests after warmup:
**p50 = 13.5ms, p95 = 16.3ms**.

**SHAP feature importance** (mean |SHAP value| over 500 test samples) confirms the EDA: contract
type and tenure dominate.

| Rank | Feature | Mean \|SHAP\| |
|---|---|---|
| 1 | Contract = Month-to-month | 0.571 |
| 2 | tenure | 0.344 |
| 3 | OnlineSecurity = No | 0.234 |
| 4 | Contract = Two year | 0.219 |
| 5 | InternetService = Fiber optic | 0.210 |

![SHAP summary](docs/shap_summary.png)

See `docs/shap_feature_importance.png` for the bar ranking, and
`notebooks/01_eda.ipynb` for the exploratory analysis behind these choices.

## 5. How to run locally

```bash
# 1. Setup
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash; use .venv\Scripts\activate.bat on cmd
pip install -r requirements-dev.txt

# 2. Train (writes models/model.joblib + models/metrics.json)
python -m src.model.train

# 3. (optional) Explainability report (writes docs/shap_*.png)
python -m src.model.evaluate

# 4. Run the API
uvicorn api.main:app --app-dir src --reload
# → http://127.0.0.1:8000/docs for interactive Swagger UI

# 5. Tests + lint
pytest tests/ -v
ruff check src/ tests/
```

**Run with Docker instead** (uses the already-trained model committed in `models/`):

```bash
docker build -t churn-pipeline-api .
docker run -p 8080:8080 churn-pipeline-api
curl http://localhost:8080/health
```

Example prediction:

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85
  }'
# {"churn_probability": 0.81, "churn_prediction": "Yes", "risk_band": "high"}
```

## 6. Live deploy

Not deployed yet. `Dockerfile` and `deploy/cloudrun.yaml` are ready; the local Docker path above
is the current way to verify the service end to end (see ADR-006 in `docs/decisions.md` for why
deploy was sequenced after local verification instead of before).

## 7. Limitations and next steps

- **Recall ceiling (~0.76–0.78)**: with only demographic + subscription features (no usage logs,
  support tickets, or payment history), there's a hard ceiling on how separable churners are from
  this dataset alone — both the baseline and the tuned model land in the same range.
- **Targeting is risk × value, not uplift**: the policy contacts customers likely to churn
  and worth saving, but it can't tell who would actually *respond* to an offer (some
  customers react negatively to retention outreach). That needs randomized treatment data
  and an uplift model (e.g. scikit-uplift / CausalML T-learner) — this dataset has none.
- **Business assumptions are placeholders**: save rate, horizon and costs live in one
  dataclass (`src/model/policy.py`) for a retention team to replace with real numbers.
- **No data drift monitoring**: the model is trained once, offline. Project 4 (MLOps) builds
  monitoring and automated retraining on top of this exact model.
- **No auth on the API**: `/predict` is open — fine for a portfolio demo, not for production.
- **Optuna search is CV-only**, not nested CV — reported test metrics come from a single train/test
  split (`random_state=42`), not a distribution across splits. Acceptable for a portfolio project,
  worth flagging if this were a real production model.
- **Next step**: deploy to Cloud Run using `deploy/cloudrun.yaml` and link the live endpoint here.
