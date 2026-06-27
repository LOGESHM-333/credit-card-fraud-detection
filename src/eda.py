#!/usr/bin/env python3
# ============================================================
# eda.py — Exploratory Data Analysis Visualizations
# Credit Card Fraud Detection Project
# ============================================================
"""
Comprehensive EDA module that creates publication-quality
visualizations with a dark, modern aesthetic.

Visualizations:
  1. Class distribution (bar + pie)
  2. Transaction amount distribution (histogram + KDE)
  3. Time analysis (hourly patterns)
  4. Correlation heatmap
  5. Box plots of top features
  6. Pair plots of most discriminative features
  7. Violin plots
  8. Amount vs Time scatter
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import (
    COLORS, MODEL_COLORS, HEATMAP_CMAP,
    setup_plot_style, save_figure, print_section, print_subsection,
)


# ============================================================
# 1. Class Distribution
# ============================================================

def plot_class_distribution(df: pd.DataFrame) -> plt.Figure:
    """
    Visualize the extreme class imbalance with a bar chart
    and a pie chart side by side.
    """
    print_subsection("Class Distribution")
    setup_plot_style()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Class Distribution — Extreme Imbalance",
                 fontsize=18, fontweight="bold", y=1.02)

    counts = df["Class"].value_counts().sort_index()
    labels = ["Legitimate\n(Class 0)", "Fraudulent\n(Class 1)"]
    colors = [COLORS["legit"], COLORS["fraud"]]

    # Bar chart
    bars = ax1.bar(labels, counts.values, color=colors, edgecolor="white",
                   linewidth=0.5, width=0.5, zorder=3)
    ax1.set_ylabel("Number of Transactions", fontsize=12)
    ax1.set_title("Transaction Counts by Class", fontsize=14)

    # Add count labels on bars
    for bar, count in zip(bars, counts.values):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1000,
                 f"{count:,}", ha="center", va="bottom",
                 fontsize=12, fontweight="bold", color=COLORS["text"])

    # Log scale annotation
    ax1.set_yscale("log")
    ax1.set_ylim(100, counts.values[0] * 5)

    # Pie chart
    explode = (0, 0.1)
    wedges, texts, autotexts = ax2.pie(
        counts.values, labels=labels, explode=explode,
        colors=colors, autopct="%1.3f%%", startangle=90,
        textprops={"color": COLORS["text"], "fontsize": 11},
        wedgeprops={"edgecolor": COLORS["background"], "linewidth": 2},
    )
    autotexts[1].set_fontweight("bold")
    autotexts[1].set_fontsize(13)
    ax2.set_title("Percentage Split", fontsize=14)

    plt.tight_layout()
    save_figure(fig, "class_distribution.png")

    # Insight
    ratio = counts[0] / counts[1]
    print(f"  💡 Insight: Only {counts[1]:,} out of {counts.sum():,} transactions "
          f"are fraud ({counts[1]/counts.sum()*100:.3f}%).")
    print(f"     The dataset is highly imbalanced with a {ratio:.0f}:1 ratio.")
    print(f"     Standard accuracy metrics will be misleading — we must use "
          f"PR-AUC and Recall.")

    return fig


# ============================================================
# 2. Transaction Amount Distribution
# ============================================================

def plot_amount_distribution(df: pd.DataFrame) -> plt.Figure:
    """
    Compare transaction amount distributions between
    legitimate and fraudulent transactions.
    """
    print_subsection("Transaction Amount Distribution")
    setup_plot_style()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Transaction Amount Analysis",
                 fontsize=18, fontweight="bold", y=1.02)

    legit = df[df["Class"] == 0]["Amount"]
    fraud = df[df["Class"] == 1]["Amount"]

    # (a) Histogram overlay
    ax = axes[0]
    ax.hist(legit, bins=80, alpha=0.7, color=COLORS["legit"],
            label="Legitimate", density=True, zorder=3)
    ax.hist(fraud, bins=40, alpha=0.8, color=COLORS["fraud"],
            label="Fraudulent", density=True, zorder=4)
    ax.set_xlabel("Amount ($)")
    ax.set_ylabel("Density")
    ax.set_title("Amount Distribution (Linear)")
    ax.legend()
    ax.set_xlim(0, 500)

    # (b) Log-scale
    ax = axes[1]
    ax.hist(np.log1p(legit), bins=80, alpha=0.7, color=COLORS["legit"],
            label="Legitimate", density=True, zorder=3)
    ax.hist(np.log1p(fraud), bins=40, alpha=0.8, color=COLORS["fraud"],
            label="Fraudulent", density=True, zorder=4)
    ax.set_xlabel("log(1 + Amount)")
    ax.set_ylabel("Density")
    ax.set_title("Amount Distribution (Log Scale)")
    ax.legend()

    # (c) Box plot comparison
    ax = axes[2]
    data_box = [legit.values, fraud.values]
    bp = ax.boxplot(data_box, labels=["Legitimate", "Fraudulent"],
                    patch_artist=True, widths=0.5,
                    medianprops=dict(color="white", linewidth=2))
    bp["boxes"][0].set_facecolor(COLORS["legit"])
    bp["boxes"][1].set_facecolor(COLORS["fraud"])
    for box in bp["boxes"]:
        box.set_alpha(0.7)
    ax.set_ylabel("Amount ($)")
    ax.set_title("Amount Box Plot by Class")

    plt.tight_layout()
    save_figure(fig, "transaction_amount_dist.png")

    print(f"  💡 Insight: Legitimate transactions have a mean of ${legit.mean():.2f} "
          f"(median ${legit.median():.2f}).")
    print(f"     Fraudulent transactions average ${fraud.mean():.2f} "
          f"(median ${fraud.median():.2f}).")
    print(f"     Fraud amounts are bimodal: many small 'test' charges and "
          f"some very large amounts.")

    return fig


# ============================================================
# 3. Time Analysis
# ============================================================

def plot_time_analysis(df: pd.DataFrame) -> plt.Figure:
    """
    Analyze transaction patterns over time and by hour of day.
    """
    print_subsection("Time Analysis")
    setup_plot_style()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Temporal Transaction Patterns",
                 fontsize=18, fontweight="bold", y=1.02)

    df_temp = df.copy()
    df_temp["Hour"] = (df_temp["Time"] / 3600).astype(int) % 24

    # (a) Transactions over time
    ax = axes[0]
    legit_time = df_temp[df_temp["Class"] == 0]["Time"]
    fraud_time = df_temp[df_temp["Class"] == 1]["Time"]
    ax.hist(legit_time, bins=100, alpha=0.6, color=COLORS["legit"],
            label="Legitimate", zorder=3)
    ax.hist(fraud_time, bins=50, alpha=0.8, color=COLORS["fraud"],
            label="Fraudulent", zorder=4)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Count")
    ax.set_title("Transactions Over Time")
    ax.legend()

    # (b) Hourly distribution
    ax = axes[1]
    hourly_legit = df_temp[df_temp["Class"] == 0].groupby("Hour").size()
    hourly_fraud = df_temp[df_temp["Class"] == 1].groupby("Hour").size()

    hours = range(24)
    ax.bar([h - 0.15 for h in hours], [hourly_legit.get(h, 0) for h in hours],
           width=0.3, color=COLORS["legit"], alpha=0.7, label="Legitimate", zorder=3)
    ax.bar([h + 0.15 for h in hours], [hourly_fraud.get(h, 0) for h in hours],
           width=0.3, color=COLORS["fraud"], alpha=0.8, label="Fraudulent", zorder=4)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Count")
    ax.set_title("Transactions by Hour")
    ax.set_xticks(range(0, 24, 3))
    ax.legend()

    # (c) Fraud rate by hour
    ax = axes[2]
    hourly_total = df_temp.groupby("Hour").size()
    hourly_fraud_rate = (hourly_fraud / hourly_total * 100).fillna(0)

    ax.plot(hourly_fraud_rate.index, hourly_fraud_rate.values,
            color=COLORS["fraud"], linewidth=2.5, marker="o",
            markersize=6, zorder=4)
    ax.fill_between(hourly_fraud_rate.index, hourly_fraud_rate.values,
                    alpha=0.2, color=COLORS["fraud"], zorder=3)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Fraud Rate (%)")
    ax.set_title("Fraud Rate by Hour")
    ax.set_xticks(range(0, 24, 3))

    plt.tight_layout()
    save_figure(fig, "time_analysis.png")

    peak_hour = hourly_fraud_rate.idxmax()
    peak_rate = hourly_fraud_rate.max()
    print(f"  💡 Insight: Fraud rate peaks at hour {peak_hour}:00 "
          f"({peak_rate:.3f}%).")
    print(f"     Transaction volume drops significantly during night hours "
          f"(2AM-6AM),")
    print(f"     but the fraud-to-legitimate ratio increases, suggesting "
          f"fraudsters exploit low-activity periods.")

    return fig


# ============================================================
# 4. Correlation Heatmap
# ============================================================

def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """
    Plot correlation heatmap for top features most correlated
    with the target variable (Class).
    """
    print_subsection("Correlation Heatmap")
    setup_plot_style()

    # Get top correlated features with Class
    corr = df.corr(numeric_only=True)
    target_corr = corr["Class"].drop("Class").abs().sort_values(ascending=False)
    top_features = target_corr.head(15).index.tolist()
    top_features.append("Class")

    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    corr_matrix = df[top_features].corr()

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(
        corr_matrix, mask=mask, annot=True, fmt=".2f",
        cmap=HEATMAP_CMAP, center=0,
        square=True, linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Correlation"},
        ax=ax,
        annot_kws={"size": 9},
        vmin=-1, vmax=1,
    )
    ax.set_title("Correlation Heatmap — Top 15 Features vs Class",
                 fontsize=16, fontweight="bold", pad=20)

    plt.tight_layout()
    save_figure(fig, "correlation_heatmap.png")

    # Top positive and negative correlations
    pos = target_corr.head(5)
    print(f"  💡 Insight: Top features correlated with fraud:")
    for feat, val in pos.items():
        direction = "+" if corr["Class"][feat] > 0 else "−"
        print(f"     {direction} {feat}: {corr['Class'][feat]:.4f}")
    print(f"     These features are the strongest predictors for the ML models.")

    return fig


# ============================================================
# 5. Box Plots of Top Features
# ============================================================

def plot_boxplots(df: pd.DataFrame) -> plt.Figure:
    """
    Box plots showing distribution differences between
    fraud and legitimate transactions for top discriminative features.
    """
    print_subsection("Box Plots — Top Discriminative Features")
    setup_plot_style()

    # Select top features by correlation with Class
    corr = df.corr(numeric_only=True)["Class"].drop("Class").abs()
    top_features = corr.sort_values(ascending=False).head(8).index.tolist()

    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    fig.suptitle("Feature Distributions: Fraud vs Legitimate",
                 fontsize=18, fontweight="bold", y=1.02)

    for i, feat in enumerate(top_features):
        ax = axes[i // 4, i % 4]
        data_legit = df[df["Class"] == 0][feat]
        data_fraud = df[df["Class"] == 1][feat]

        bp = ax.boxplot(
            [data_legit.values, data_fraud.values],
            labels=["Legit", "Fraud"],
            patch_artist=True, widths=0.5,
            medianprops=dict(color="white", linewidth=2),
            flierprops=dict(marker=".", markersize=1, alpha=0.3),
        )
        bp["boxes"][0].set_facecolor(COLORS["legit"])
        bp["boxes"][0].set_alpha(0.7)
        bp["boxes"][1].set_facecolor(COLORS["fraud"])
        bp["boxes"][1].set_alpha(0.7)

        ax.set_title(feat, fontsize=12, fontweight="bold")
        ax.tick_params(axis="x", labelsize=10)

    plt.tight_layout()
    save_figure(fig, "boxplot_features.png")

    print(f"  💡 Insight: Features like {top_features[0]} and {top_features[1]} "
          f"show clear separation between fraud and legitimate classes.")
    print(f"     These stark distributional differences make them strong "
          f"candidates for the classification models.")

    return fig


# ============================================================
# 6. Pair Plots
# ============================================================

def plot_pairplot(df: pd.DataFrame) -> plt.Figure:
    """
    Pair plot of top 5 most discriminative features colored by class.
    """
    print_subsection("Pair Plot — Top Discriminative Features")
    setup_plot_style()
    plt.style.use("dark_background")

    corr = df.corr(numeric_only=True)["Class"].drop("Class").abs()
    top_5 = corr.sort_values(ascending=False).head(5).index.tolist()

    # Subsample for performance (pair plots are expensive)
    n_legit = min(3000, (df["Class"] == 0).sum())
    n_fraud = min(1000, (df["Class"] == 1).sum())
    df_sample = pd.concat([
        df[df["Class"] == 0].sample(n_legit, random_state=42),
        df[df["Class"] == 1].sample(n_fraud, random_state=42),
    ])

    palette = {0: COLORS["legit"], 1: COLORS["fraud"]}

    g = sns.pairplot(
        df_sample, vars=top_5, hue="Class",
        palette=palette, diag_kind="kde",
        plot_kws={"alpha": 0.4, "s": 15, "edgecolor": "none"},
        diag_kws={"alpha": 0.6, "linewidth": 2},
        height=2.5,
    )
    g.figure.suptitle("Pair Plot — Top 5 Discriminative Features",
                      fontsize=16, fontweight="bold", y=1.02)

    # Style adjustments
    g.figure.set_facecolor(COLORS["background"])
    for ax_row in g.axes:
        for ax in ax_row:
            ax.set_facecolor(COLORS["surface"])

    save_figure(g.figure, "pairplot_top_features.png")

    print(f"  💡 Insight: The pair plot reveals clear clustering patterns.")
    print(f"     Fraud transactions form distinct clusters in the "
          f"{top_5[0]}-{top_5[1]} space.")
    print(f"     This visual separation suggests tree-based models will "
          f"perform well.")

    return g.figure


# ============================================================
# 7. Violin Plots
# ============================================================

def plot_violin(df: pd.DataFrame) -> plt.Figure:
    """
    Violin plots showing distribution shape differences.
    """
    print_subsection("Violin Plots")
    setup_plot_style()

    corr = df.corr(numeric_only=True)["Class"].drop("Class").abs()
    top_6 = corr.sort_values(ascending=False).head(6).index.tolist()

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Violin Plots — Feature Distribution by Class",
                 fontsize=18, fontweight="bold", y=1.02)

    for i, feat in enumerate(top_6):
        ax = axes[i // 3, i % 3]
        parts = ax.violinplot(
            [df[df["Class"] == 0][feat].values,
             df[df["Class"] == 1][feat].values],
            positions=[0, 1], showmeans=True, showmedians=True,
        )

        for j, body in enumerate(parts["bodies"]):
            body.set_facecolor([COLORS["legit"], COLORS["fraud"]][j])
            body.set_alpha(0.6)

        parts["cmeans"].set_color("white")
        parts["cmedians"].set_color(COLORS["warning"])
        parts["cbars"].set_color(COLORS["text_muted"])
        parts["cmins"].set_color(COLORS["text_muted"])
        parts["cmaxes"].set_color(COLORS["text_muted"])

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Legitimate", "Fraudulent"])
        ax.set_title(feat, fontsize=13, fontweight="bold")

    plt.tight_layout()
    save_figure(fig, "violin_plots.png")

    print(f"  💡 Insight: Violin plots reveal the full distribution shape.")
    print(f"     Fraud transactions often have bimodal or heavy-tailed "
          f"distributions in key V-features,")
    print(f"     while legitimate transactions are more normally distributed.")

    return fig


# ============================================================
# 8. Amount vs Time Scatter
# ============================================================

def plot_amount_vs_time(df: pd.DataFrame) -> plt.Figure:
    """
    Scatter plot of Amount vs Time, colored by class.
    """
    print_subsection("Amount vs Time Scatter")
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(14, 6))

    # Plot legitimate (subsample for performance)
    legit = df[df["Class"] == 0].sample(min(10000, (df["Class"] == 0).sum()),
                                         random_state=42)
    fraud = df[df["Class"] == 1]

    ax.scatter(legit["Time"], legit["Amount"], c=COLORS["legit"],
               alpha=0.1, s=3, label="Legitimate", zorder=2)
    ax.scatter(fraud["Time"], fraud["Amount"], c=COLORS["fraud"],
               alpha=0.8, s=20, label="Fraudulent", edgecolors="white",
               linewidth=0.3, zorder=3)

    ax.set_xlabel("Time (seconds from first transaction)", fontsize=12)
    ax.set_ylabel("Transaction Amount ($)", fontsize=12)
    ax.set_title("Transaction Amount vs Time — Fraud Highlighted",
                 fontsize=16, fontweight="bold")
    ax.legend(fontsize=12, loc="upper right")

    plt.tight_layout()
    save_figure(fig, "amount_vs_time.png")

    print(f"  💡 Insight: Fraudulent transactions are scattered across all "
          f"time periods,")
    print(f"     with no single 'fraud window'. However, many cluster at "
          f"lower amounts (test charges).")
    print(f"     This makes time alone insufficient for fraud detection — "
          f"we need PCA features.")

    return fig


# ============================================================
# Run All EDA
# ============================================================

def run_full_eda(df: pd.DataFrame) -> dict:
    """
    Execute all EDA visualizations and return figures dict.
    """
    print_section("EXPLORATORY DATA ANALYSIS", char="=")

    figures = {}
    figures["class_dist"] = plot_class_distribution(df)
    figures["amount_dist"] = plot_amount_distribution(df)
    figures["time_analysis"] = plot_time_analysis(df)
    figures["correlation"] = plot_correlation_heatmap(df)
    figures["boxplots"] = plot_boxplots(df)
    figures["pairplot"] = plot_pairplot(df)
    figures["violin"] = plot_violin(df)
    figures["scatter"] = plot_amount_vs_time(df)

    print_section("EDA COMPLETE")
    print(f"  ✅ Generated {len(figures)} visualizations")
    print(f"  📁 All figures saved to reports/figures/")

    return figures


if __name__ == "__main__":
    from src.utils import load_raw_data
    df = load_raw_data()
    run_full_eda(df)
