"""Calibrated probabilities and an expected-value retention policy.

Run with: python -m src.model.retention   (after src.model.train)
Writes: models/calibrator.joblib, models/retention_policy.json

Why (docs/decisions.md ADR-009): the XGBoost model is trained with
scale_pos_weight ~2.8 to favour recall, which inflates its scores — a raw 0.57
corresponds to ~35% observed churn. That is fine for ranking, wrong for anything
that multiplies a probability by money. An isotonic calibrator is fitted on
5-fold out-of-fold scores from the training split (the test set is only used to
report), and the API returns the calibrated probability.

The policy contacts a customer when the expected value of the offer is positive:

    EV = p_churn * save_rate * MonthlyCharges * horizon_months
         - (contact_cost + incentive_months * MonthlyCharges)

The defaults below are placeholders a retention team would replace with its own
numbers; they are stored in retention_policy.json and echoed by the API so every
recommendation carries the assumptions it was made under. EV targeting ranks by
churn risk x value, not by response to the offer — the latter needs uplift
modelling and A/B data this dataset doesn't have (README §7).
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from model.policy import RetentionAssumptions, expected_value, realized_value
from model.train import split_data
from pipeline.clean import clean
from pipeline.ingest import load_raw_data

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def fit_calibrator(pipeline, X_train, y_train, random_state: int = 42) -> IsotonicRegression:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    oof = cross_val_predict(clone(pipeline), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof, np.asarray(y_train))


def evaluate_policies(raw, calibrated, y, monthly, a: RetentionAssumptions = RetentionAssumptions()) -> dict:
    ev = expected_value(calibrated, monthly, a)
    policies = {
        "contact_everyone": np.ones_like(raw, dtype=bool),
        "raw_threshold_0.5": raw >= 0.5,
        "expected_value_positive": ev > 0,
        "oracle_churners_only": np.asarray(y).astype(bool),
    }
    return {
        name: {
            "contacted": int(mask.sum()),
            "contacted_share": float(mask.mean()),
            "value": realized_value(y, monthly, mask, a),
        }
        for name, mask in policies.items()
    }


def main():
    pipeline = joblib.load(MODELS_DIR / "model.joblib")
    X_train, X_test, y_train, y_test = split_data(clean(load_raw_data()))

    print("Fitting isotonic calibrator on 5-fold out-of-fold scores (train split only)...")
    calibrator = fit_calibrator(pipeline, X_train, y_train)

    raw = pipeline.predict_proba(X_test)[:, 1]
    calibrated = calibrator.predict(raw)
    y = np.asarray(y_test)
    monthly = X_test["MonthlyCharges"].values

    def brier(p):
        return float(np.mean((p - y) ** 2))

    a = RetentionAssumptions()
    report = {
        "assumptions": asdict(a),
        "calibration_test": {
            "base_rate": float(y.mean()),
            "mean_raw_score": float(raw.mean()),
            "mean_calibrated": float(calibrated.mean()),
            "brier_raw": brier(raw),
            "brier_calibrated": brier(calibrated),
        },
        "policies_test": evaluate_policies(raw, calibrated, y, monthly, a),
    }
    for k, v in report["calibration_test"].items():
        print(f"  {k}: {v:.4f}")
    for name, v in report["policies_test"].items():
        share = f"({v['contacted_share']:.0%})"
        print(f"  {name:26s} contacts {v['contacted']:5d} {share:6s} value {v['value']:10.0f}")

    joblib.dump(calibrator, MODELS_DIR / "calibrator.joblib")
    with open(MODELS_DIR / "retention_policy.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
