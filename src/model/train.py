"""Train the churn model: Logistic Regression baseline vs tuned XGBoost.

Run with: python -m src.model.train
Writes: models/model.joblib (full sklearn Pipeline, raw features in -> proba out)
        models/metrics.json  (baseline vs final model comparison, exposed by /metrics)
"""

import json
import sys
import time
from pathlib import Path

import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pipeline.clean import TARGET_COLUMN, clean
from pipeline.features import build_feature_pipeline, build_preprocessor
from pipeline.ingest import load_raw_data

optuna.logging.set_verbosity(optuna.logging.WARNING)

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
RANDOM_STATE = 42


def split_data(df):
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        steps=[
            ("business_features", build_feature_pipeline()),
            ("preprocess", build_preprocessor()),
            ("clf", classifier),
        ]
    )


def evaluate(pipeline: Pipeline, X_test, y_test) -> dict:
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "pr_auc": average_precision_score(y_test, y_proba),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train_baseline(X_train, y_train) -> Pipeline:
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def tune_xgboost(X_train, y_train, n_trials: int = 30) -> dict:
    """Optuna search maximizing CV recall (business cost of a missed churner is high)."""
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        classifier = XGBClassifier(
            **params,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
        )
        pipeline = build_pipeline(classifier)
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, study.best_value


def train_final_xgboost(X_train, y_train, best_params: dict) -> Pipeline:
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    classifier = XGBClassifier(
        **best_params,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
    )
    pipeline = build_pipeline(classifier)
    pipeline.fit(X_train, y_train)
    return pipeline


def main(n_trials: int = 30):
    import joblib

    print("Loading and cleaning data...")
    df = clean(load_raw_data())
    X_train, X_test, y_train, y_test = split_data(df)

    print("Training baseline (Logistic Regression)...")
    t0 = time.time()
    baseline = train_baseline(X_train, y_train)
    baseline_metrics = evaluate(baseline, X_test, y_test)
    baseline_metrics["train_seconds"] = round(time.time() - t0, 2)
    print(f"  baseline: {baseline_metrics}")

    print(f"Tuning XGBoost with Optuna ({n_trials} trials)...")
    t0 = time.time()
    best_params, best_cv_f1 = tune_xgboost(X_train, y_train, n_trials=n_trials)
    print(f"  best CV F1: {best_cv_f1:.4f}, params: {best_params}")

    print("Refitting final XGBoost on full training set...")
    final_model = train_final_xgboost(X_train, y_train, best_params)
    final_metrics = evaluate(final_model, X_test, y_test)
    final_metrics["train_seconds"] = round(time.time() - t0, 2)
    final_metrics["best_params"] = best_params
    final_metrics["cv_f1"] = best_cv_f1
    print(f"  final (xgboost): {final_metrics}")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(final_model, MODELS_DIR / "model.joblib")

    metrics_report = {
        "baseline_logistic_regression": baseline_metrics,
        "final_xgboost": final_metrics,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "churn_rate_test": float(y_test.mean()),
    }
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_report, f, indent=2)

    print(f"\nSaved model to {MODELS_DIR / 'model.joblib'}")
    print(f"Saved metrics to {MODELS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
