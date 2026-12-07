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


BG, FG, DIM, GRID = "#121218", "#F5F5F7", "#8A8A94", "#2A2A33"
DARK_RC = {
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": DIM, "text.color": FG,
    "xtick.color": DIM, "ytick.color": DIM, "font.size": 11,
}


def pretty_name(name: str) -> str:
    """'cat__Contract_Month-to-month' -> 'Contract = Month-to-month', 'num__tenure' -> 'tenure'."""
    kind, _, rest = name.partition("__")
    if kind == "cat" and "_" in rest:
        col, _, value = rest.partition("_")
        return f"{col} = {value}"
    return rest or name


def _darken(fig) -> None:
    """SHAP hard-codes some greys for text and the colorbar; repaint them for the dark theme."""
    for ax in fig.axes:
        ax.set_facecolor(BG)
        for spine in ax.spines.values():
            spine.set_color(GRID)
        ax.tick_params(colors=DIM)
        ax.xaxis.label.set_color(DIM)
        ax.yaxis.label.set_color(DIM)
        for label in ax.get_yticklabels():
            label.set_color(FG)
    for text in fig.findobj(plt.Text):
        if text.get_color() in ("#333333", "black", "#000000", "k"):
            text.set_color(DIM)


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

    names = [pretty_name(n) for n in feature_names]
    with plt.rc_context(DARK_RC):
        plt.figure()
        shap.summary_plot(shap_values, X_transformed, feature_names=names, show=False, plot_size=(9, 6.5))
        _darken(plt.gcf())
        plt.savefig(DOCS_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()

        plt.figure()
        shap.summary_plot(
            shap_values,
            X_transformed,
            feature_names=names,
            plot_type="bar",
            color="#5B8CFF",
            show=False,
            plot_size=(9, 6.5),
        )
        _darken(plt.gcf())
        plt.savefig(DOCS_DIR / "shap_feature_importance.png", dpi=150, bbox_inches="tight")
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
