#!/usr/bin/env python3
# ============================================================
# model_evaluation.py — Model Evaluation & Comparison
# Credit Card Fraud Detection Project
# ============================================================
"""
Comprehensive model evaluation module:
  - Per-model metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC)
  - Confusion matrices
  - ROC curves (all models overlaid)
  - Precision-Recall curves (all models overlaid)
  - Model comparison bar chart
  - Feature importance (built-in + SHAP)
  - Best model identification
"""

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import (
    COLORS, MODEL_COLORS,
    setup_plot_style, save_figure,
    print_section, print_subsection,
    get_models_path,
)


# ============================================================
# Per-Model Evaluation
# ============================================================

def evaluate_model(
    name: str,
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """
    Evaluate a single model on the test set.

    Returns dict with all metrics and prediction arrays.
    """
    y_pred = model.predict(X_test)

    # Get probabilities (for ROC/PR curves)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_test)
    else:
        y_prob = y_pred.astype(float)

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "PR-AUC": average_precision_score(y_test, y_prob),
    }

    return {
        "metrics": metrics,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Legitimate", "Fraudulent"]
        ),
    }


def evaluate_all_models(
    trained_models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """
    Evaluate all trained models and return results dict.
    """
    print_section("MODEL EVALUATION", char="█")
    results = {}

    for name, info in trained_models.items():
        print_subsection(name)
        model = info["model"]
        eval_result = evaluate_model(name, model, X_test, y_test)
        eval_result["training_time"] = info["time"]
        results[name] = eval_result

        # Print metrics
        m = eval_result["metrics"]
        print(f"  Accuracy:  {m['Accuracy']:.4f}")
        print(f"  Precision: {m['Precision']:.4f}")
        print(f"  Recall:    {m['Recall']:.4f}")
        print(f"  F1 Score:  {m['F1 Score']:.4f}")
        print(f"  ROC-AUC:   {m['ROC-AUC']:.4f}")
        print(f"  PR-AUC:    {m['PR-AUC']:.4f}  ← Primary metric")

    return results


# ============================================================
# Metrics Comparison Table
# ============================================================

def create_metrics_table(eval_results: dict) -> pd.DataFrame:
    """
    Create a comparison DataFrame of all model metrics.
    """
    print_section("Model Comparison Table")

    rows = []
    for name, result in eval_results.items():
        row = {"Model": name, **result["metrics"],
               "Train Time (s)": result["training_time"]}
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Model")

    # Highlight best values
    print(df.round(4).to_string())

    # Identify best model by PR-AUC
    best_model = df["PR-AUC"].idxmax()
    print(f"\n  🏆 Best model by PR-AUC: {best_model} "
          f"({df.loc[best_model, 'PR-AUC']:.4f})")

    return df


# ============================================================
# Confusion Matrices
# ============================================================

def plot_confusion_matrices(eval_results: dict, y_test: pd.Series) -> plt.Figure:
    """
    Plot confusion matrices for all models in a grid.
    """
    print_subsection("Confusion Matrices")
    setup_plot_style()

    n_models = len(eval_results)
    n_cols = min(3, n_models)
    n_rows = (n_models + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    fig.suptitle("Confusion Matrices — All Models",
                 fontsize=18, fontweight="bold", y=1.02)

    if n_models == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, (name, result) in enumerate(eval_results.items()):
        ax = axes[i]
        cm = result["confusion_matrix"]

        # Normalize for color intensity
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

        sns.heatmap(
            cm, annot=True, fmt=",d", cmap="Blues",
            xticklabels=["Legit", "Fraud"],
            yticklabels=["Legit", "Fraud"],
            ax=ax, linewidths=0.5,
            annot_kws={"size": 14, "fontweight": "bold"},
            cbar=False,
        )
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("Actual", fontsize=11)
        ax.set_title(name, fontsize=13, fontweight="bold")

        # Add percentages as secondary annotations
        for j in range(2):
            for k in range(2):
                pct = cm_norm[j, k] * 100
                ax.text(k + 0.5, j + 0.75, f"({pct:.1f}%)",
                        ha="center", va="center", fontsize=9,
                        color="gray")

    # Hide unused axes
    for i in range(n_models, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    save_figure(fig, "confusion_matrices.png")
    return fig


# ============================================================
# ROC Curves
# ============================================================

def plot_roc_curves(eval_results: dict, y_test: pd.Series) -> plt.Figure:
    """
    Overlay ROC curves for all models.
    """
    print_subsection("ROC Curves")
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(10, 8))

    for name, result in eval_results.items():
        fpr, tpr, _ = roc_curve(y_test, result["y_prob"])
        auc_score = result["metrics"]["ROC-AUC"]
        color = MODEL_COLORS.get(name, COLORS["primary"])

        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_score:.4f})",
                color=color, linewidth=2.5)

    # Random classifier baseline
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1,
            label="Random (AUC=0.5)")

    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curves — Model Comparison",
                 fontsize=16, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])

    plt.tight_layout()
    save_figure(fig, "roc_curves.png")
    return fig


# ============================================================
# Precision-Recall Curves
# ============================================================

def plot_pr_curves(eval_results: dict, y_test: pd.Series) -> plt.Figure:
    """
    Overlay Precision-Recall curves for all models.
    This is the PRIMARY evaluation for imbalanced data.
    """
    print_subsection("Precision-Recall Curves (Primary Metric)")
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(10, 8))

    baseline = y_test.mean()

    for name, result in eval_results.items():
        precision, recall, _ = precision_recall_curve(y_test, result["y_prob"])
        ap_score = result["metrics"]["PR-AUC"]
        color = MODEL_COLORS.get(name, COLORS["primary"])

        ax.plot(recall, precision, label=f"{name} (AP={ap_score:.4f})",
                color=color, linewidth=2.5)

    # Baseline (random classifier)
    ax.axhline(y=baseline, color="gray", linestyle="--", alpha=0.5,
               label=f"Baseline ({baseline:.4f})")

    ax.set_xlabel("Recall", fontsize=13)
    ax.set_ylabel("Precision", fontsize=13)
    ax.set_title("Precision-Recall Curves — Model Comparison\n"
                 "(Primary evaluation metric for imbalanced data)",
                 fontsize=16, fontweight="bold")
    ax.legend(loc="upper right", fontsize=11)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])

    plt.tight_layout()
    save_figure(fig, "pr_curves.png")
    return fig


# ============================================================
# Model Comparison Bar Chart
# ============================================================

def plot_model_comparison(metrics_df: pd.DataFrame) -> plt.Figure:
    """
    Grouped bar chart comparing all metrics across models.
    """
    print_subsection("Model Comparison Chart")
    setup_plot_style()

    metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1 Score",
                       "ROC-AUC", "PR-AUC"]
    df_plot = metrics_df[metrics_to_plot]

    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(df_plot.index))
    width = 0.12
    multiplier = 0

    colors = [COLORS["primary"], COLORS["info"], COLORS["warning"],
              COLORS["success"], COLORS["secondary"], COLORS["danger"]]

    for i, metric in enumerate(metrics_to_plot):
        offset = width * multiplier
        bars = ax.bar(x + offset, df_plot[metric], width,
                      label=metric, color=colors[i], alpha=0.85,
                      edgecolor="white", linewidth=0.5, zorder=3)
        multiplier += 1

    ax.set_xlabel("Model", fontsize=13)
    ax.set_ylabel("Score", fontsize=13)
    ax.set_title("Model Performance Comparison — All Metrics",
                 fontsize=16, fontweight="bold")
    ax.set_xticks(x + width * 2.5)
    ax.set_xticklabels(df_plot.index, rotation=15, ha="right", fontsize=10)
    ax.legend(loc="lower right", fontsize=10, ncol=2)
    ax.set_ylim(0, 1.1)

    # Add gridlines
    ax.yaxis.grid(True, alpha=0.3)

    plt.tight_layout()
    save_figure(fig, "model_comparison.png")
    return fig


# ============================================================
# Feature Importance
# ============================================================

def plot_feature_importance(
    trained_models: dict,
    feature_names: list,
    top_n: int = 15,
) -> plt.Figure:
    """
    Plot feature importance from tree-based models.
    """
    print_subsection("Feature Importance")
    setup_plot_style()

    # Use Random Forest for built-in importance
    if "Random Forest" in trained_models:
        model = trained_models["Random Forest"]["model"]
        importance = model.feature_importances_
        model_name = "Random Forest"
    elif "XGBoost" in trained_models:
        model = trained_models["XGBoost"]["model"]
        importance = model.feature_importances_
        model_name = "XGBoost"
    else:
        print("  ⚠️ No tree-based model available for feature importance.")
        return None

    # Sort and select top N
    indices = np.argsort(importance)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_importance = importance[indices]

    fig, ax = plt.subplots(figsize=(12, 7))

    # Horizontal bar chart
    y_pos = np.arange(len(top_features))
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top_features)))

    ax.barh(y_pos, top_importance, color=colors,
            edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title(f"Top {top_n} Feature Importance ({model_name})",
                 fontsize=16, fontweight="bold")

    # Add value labels
    for i, v in enumerate(top_importance):
        ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=10,
                color=COLORS["text"])

    plt.tight_layout()
    save_figure(fig, "feature_importance.png")

    print(f"  💡 Top 5 most important features:")
    for feat, imp in zip(top_features[:5], top_importance[:5]):
        print(f"     {feat}: {imp:.4f}")

    return fig


# ============================================================
# SHAP Analysis
# ============================================================

def plot_shap_analysis(
    model,
    X_test: pd.DataFrame,
    model_name: str = "Best Model",
    max_samples: int = 1000,
) -> plt.Figure:
    """
    Generate SHAP summary and force plots for model explainability.
    """
    print_subsection(f"SHAP Analysis ({model_name})")

    try:
        import shap

        # Subsample for performance
        if len(X_test) > max_samples:
            X_sample = X_test.sample(max_samples, random_state=42)
        else:
            X_sample = X_test

        # Choose appropriate explainer
        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.LinearExplainer(model, X_sample)

        shap_values = explainer.shap_values(X_sample)

        # Handle multi-output (some models return list)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Class 1 (fraud)

        # Summary plot (beeswarm)
        setup_plot_style()
        plt.style.use("default")  # SHAP plots work better with default style

        fig, ax = plt.subplots(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, show=False,
                          max_display=15, plot_size=None)
        plt.title(f"SHAP Feature Importance — {model_name}",
                  fontsize=16, fontweight="bold")
        plt.tight_layout()
        save_figure(plt.gcf(), "shap_summary.png")

        # Bar plot
        fig2, ax2 = plt.subplots(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, plot_type="bar",
                          show=False, max_display=15, plot_size=None)
        plt.title(f"SHAP Mean Absolute Impact — {model_name}",
                  fontsize=16, fontweight="bold")
        plt.tight_layout()
        save_figure(plt.gcf(), "shap_bar.png")

        print(f"  ✅ SHAP analysis complete. Plots saved.")
        return fig

    except Exception as e:
        print(f"  ⚠️ SHAP analysis failed: {e}")
        print(f"     This is non-critical. Skipping SHAP.")
        return None


# ============================================================
# Best Model Selection & Saving
# ============================================================

def select_best_model(
    eval_results: dict,
    trained_models: dict,
    primary_metric: str = "PR-AUC",
) -> tuple:
    """
    Select and save the best model based on the primary metric.

    Returns (best_model_name, best_model_object)
    """
    print_section("Best Model Selection")

    scores = {name: result["metrics"][primary_metric]
              for name, result in eval_results.items()}

    best_name = max(scores, key=scores.get)
    best_model = trained_models[best_name]["model"]
    best_score = scores[best_name]

    print(f"  🏆 Best Model: {best_name}")
    print(f"  📊 {primary_metric}: {best_score:.4f}")

    # Print all models ranked
    print(f"\n  {'Rank':<6} {'Model':<25} {primary_metric:>10}")
    print(f"  {'─'*6} {'─'*25} {'─'*10}")
    for rank, (name, score) in enumerate(
        sorted(scores.items(), key=lambda x: x[1], reverse=True), 1
    ):
        marker = " 🏆" if name == best_name else ""
        print(f"  {rank:<6} {name:<25} {score:>10.4f}{marker}")

    # Save best model
    path = get_models_path() / "best_model.joblib"
    joblib.dump(best_model, path)
    print(f"\n  💾 Best model saved to: {path}")

    return best_name, best_model


# ============================================================
# Full Evaluation Pipeline
# ============================================================

def run_full_evaluation(
    trained_models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list = None,
) -> dict:
    """
    Run the complete evaluation pipeline.

    Returns dict with all evaluation artifacts.
    """
    print_section("FULL MODEL EVALUATION PIPELINE", char="=")

    # 1. Evaluate all models
    eval_results = evaluate_all_models(trained_models, X_test, y_test)

    # 2. Create metrics table
    metrics_df = create_metrics_table(eval_results)

    # 3. Visualizations
    plot_confusion_matrices(eval_results, y_test)
    plot_roc_curves(eval_results, y_test)
    plot_pr_curves(eval_results, y_test)
    plot_model_comparison(metrics_df)

    # 4. Feature importance
    if feature_names:
        plot_feature_importance(trained_models, feature_names)

    # 5. Best model selection
    best_name, best_model = select_best_model(eval_results, trained_models)

    # 6. SHAP analysis on best model
    plot_shap_analysis(best_model, X_test, model_name=best_name)

    print_section("EVALUATION COMPLETE", char="=")

    return {
        "eval_results": eval_results,
        "metrics_df": metrics_df,
        "best_model_name": best_name,
        "best_model": best_model,
    }


if __name__ == "__main__":
    from src.data_preprocessing import preprocess_data
    from src.model_training import train_all_models

    data = preprocess_data()
    trained = train_all_models(
        data["X_train"], data["y_train"],
        data["X_train_resampled"], data["y_train_resampled"],
        data["quality_report"]["imbalance_ratio"],
    )
    evaluation = run_full_evaluation(
        trained, data["X_test"], data["y_test"],
        data["feature_cols"],
    )
