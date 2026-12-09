"""Generate model-specific visualizations for each trained classifier.

Run from the project root:
    python scripts/visualize_models.py

Outputs go to reports/sensor/model_plots/.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))  # so unpickling can find the `src` package

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import plot_tree

MODEL_DIR = PROJECT_ROOT / "saved_model" / "sensor"
DATA_DIR = PROJECT_ROOT / "data" / "prepared" / "sensor"
OUT_DIR = PROJECT_ROOT / "reports" / "sensor" / "model_plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["maintenance_required"]
    X = train.drop(columns=["maintenance_required"])
    return X, y


def plot_logistic_coefficients(trained, feature_names: list[str]) -> None:
    """Horizontal bar chart of logistic regression coefficients."""
    model = unwrap(trained)
    coefs = model.coef_[0]

    order = np.argsort(coefs)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["tab:red" if c < 0 else "tab:green" for c in coefs[order]]
    ax.barh(np.array(feature_names)[order], coefs[order], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Logistic Regression Coefficients\n(positive = predicts maintenance, negative = predicts no maintenance)")
    ax.set_xlabel("Coefficient value (standardized features)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "logistic_coefficients.png", dpi=150)
    plt.close(fig)
    print(f"  saved {OUT_DIR / 'logistic_coefficients.png'}")


def plot_rf_tree(model, feature_names: list[str], tree_index: int = 0) -> None:
    """Visualize one tree from the Random Forest (limited depth for readability)."""
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        model.estimators_[tree_index],
        feature_names=feature_names,
        class_names=["No maintenance", "Maintenance"],
        filled=True, rounded=True, max_depth=3, fontsize=9, ax=ax,
    )
    ax.set_title(f"Random Forest — Tree #{tree_index} (top 3 levels of 200 trees)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "random_forest_tree.png", dpi=150)
    plt.close(fig)
    print(f"  saved {OUT_DIR / 'random_forest_tree.png'}")


def plot_rf_builtin_importance(model, feature_names: list[str]) -> None:
    """Random Forest's built-in (Gini) feature importance with std across trees."""
    importances = model.feature_importances_
    std = np.std([tree.feature_importances_ for tree in model.estimators_], axis=0)
    order = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(np.array(feature_names)[order], importances[order], xerr=std[order], color="tab:blue")
    ax.set_title("Random Forest — Built-in Feature Importance (Gini)\nError bars = std across 200 trees")
    ax.set_xlabel("Mean decrease in impurity")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "random_forest_importance.png", dpi=150)
    plt.close(fig)
    print(f"  saved {OUT_DIR / 'random_forest_importance.png'}")


def plot_gb_learning_curve(model) -> None:
    """Training loss over boosting iterations for Histogram Gradient Boosting."""
    if not hasattr(model, "train_score_"):
        print("  (gradient boosting learning curve unavailable — early_stopping not recorded)")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(model.train_score_, label="Training score", color="tab:blue")
    if hasattr(model, "validation_score_") and model.validation_score_ is not None:
        ax.plot(model.validation_score_, label="Validation score", color="tab:orange")
    ax.axvline(model.n_iter_, color="grey", linestyle="--", label=f"Stopped at iter {model.n_iter_}")
    ax.set_title("Histogram Gradient Boosting — Learning Curve")
    ax.set_xlabel("Boosting iteration")
    ax.set_ylabel("Score (negative log-loss)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "gradient_boosting_learning_curve.png", dpi=150)
    plt.close(fig)
    print(f"  saved {OUT_DIR / 'gradient_boosting_learning_curve.png'}")


def unwrap(trained):
    """Return the underlying classifier from a TrainedModel / Pipeline wrapper."""
    obj = trained.pipeline if hasattr(trained, "pipeline") else trained
    if hasattr(obj, "named_steps"):
        return obj.named_steps.get("model", obj[-1])
    return obj


def main() -> None:
    X, _ = load_data()
    feature_names = list(X.columns)

    print("Loading models...")
    lr = joblib.load(MODEL_DIR / "logistic_regression.joblib")
    rf = joblib.load(MODEL_DIR / "random_forest.joblib")
    gb = joblib.load(MODEL_DIR / "hist_gradient_boosting.joblib")

    print("\nLogistic Regression:")
    plot_logistic_coefficients(lr, feature_names)

    print("\nRandom Forest:")
    plot_rf_tree(unwrap(rf), feature_names)
    plot_rf_builtin_importance(unwrap(rf), feature_names)

    print("\nHistogram Gradient Boosting:")
    plot_gb_learning_curve(unwrap(gb))

    print(f"\nAll plots written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
