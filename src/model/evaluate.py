"""Explainability report for the trained churn model (SHAP values).

Run with: python -m src.model.evaluate
Writes: docs/shap_summary.png, docs/shap_feature_importance.png,
        models/shap_top_features.json
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from model.train import split_data
from pipeline.clean import clean
from pipeline.ingest import load_raw_data

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"


def get_feature_names(pipeline) -> list[str]:
    preprocess = pipeline.named_steps["preprocess"]
    return list(preprocess.get_feature_names_out())


def compute_shap_values(pipeline, X_sample):
    business_features = pipeline.named_steps["business_features"]
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["clf"]

    X_transformed = preprocess.transform(business_features.transform(X_sample))
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_transformed)
    return shap_values, X_transformed


def main(sample_size: int = 500):
    print("Loading model and test data...")
    pipeline = joblib.load(MODELS_DIR / "model.joblib")
    df = clean(load_raw_data())
    _, X_test, _, _ = split_data(df)

    X_sample = X_test.sample(n=min(sample_size, len(X_test)), random_state=42)
    feature_names = get_feature_names(pipeline)

    print(f"Computing SHAP values for {len(X_sample)} test samples...")
    shap_values, X_transformed = compute_shap_values(pipeline, X_sample)

    DOCS_DIR.mkdir(exist_ok=True)

    plt.figure()
    shap.summary_plot(
        shap_values, X_transformed, feature_names=feature_names, show=False, plot_size=(8, 6)
    )
    plt.tight_layout()
    plt.savefig(DOCS_DIR / "shap_summary.png", dpi=110, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
        plot_size=(8, 6),
    )
    plt.tight_layout()
    plt.savefig(DOCS_DIR / "shap_feature_importance.png", dpi=110, bbox_inches="tight")
    plt.close()

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    ranking = sorted(zip(feature_names, mean_abs_shap.tolist()), key=lambda x: -x[1])
    top_features = [{"feature": name, "mean_abs_shap": round(val, 4)} for name, val in ranking[:15]]

    with open(MODELS_DIR / "shap_top_features.json", "w") as f:
        json.dump(top_features, f, indent=2)

    print("Top 10 features by mean |SHAP value|:")
    for item in top_features[:10]:
        print(f"  {item['feature']:40s} {item['mean_abs_shap']:.4f}")

    print(f"\nSaved plots to {DOCS_DIR}")
    print(f"Saved ranking to {MODELS_DIR / 'shap_top_features.json'}")


if __name__ == "__main__":
    main()
