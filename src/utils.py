#!/usr/bin/env python3
# ============================================================
# utils.py — Shared Utility Functions
# Credit Card Fraud Detection Project
# ============================================================
"""
Common utility functions used across the project modules.
Handles paths, logging, plot styling, and data I/O.
"""

import os
import warnings
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


# ============================================================
# Project Paths
# ============================================================

def get_project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).resolve().parent.parent


def get_data_path(filename: str, subdir: str = "raw") -> Path:
    """Return path to a data file."""
    return get_project_root() / "data" / subdir / filename


def get_figures_path() -> Path:
    """Return path to figures directory, creating if needed."""
    path = get_project_root() / "reports" / "figures"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_path() -> Path:
    """Return path to models directory, creating if needed."""
    path = get_project_root() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ============================================================
# Plot Styling
# ============================================================

# Custom color palette for the project
COLORS = {
    "primary": "#6366F1",      # Indigo
    "secondary": "#8B5CF6",    # Violet
    "success": "#10B981",      # Emerald
    "danger": "#EF4444",       # Red
    "warning": "#F59E0B",      # Amber
    "info": "#3B82F6",         # Blue
    "light": "#F3F4F6",        # Gray-100
    "dark": "#1F2937",         # Gray-800
    "fraud": "#EF4444",        # Red for fraud
    "legit": "#10B981",        # Green for legitimate
    "background": "#0F172A",   # Slate-900
    "surface": "#1E293B",      # Slate-800
    "text": "#F8FAFC",         # Slate-50
    "text_muted": "#94A3B8",   # Slate-400
}

# Model-specific colors
MODEL_COLORS = {
    "Logistic Regression": "#6366F1",
    "Decision Tree": "#F59E0B",
    "Random Forest": "#10B981",
    "XGBoost": "#EF4444",
    "SVM (Linear)": "#8B5CF6",
}

# Gradient palettes
GRADIENT_PALETTE = ["#6366F1", "#8B5CF6", "#A78BFA", "#C4B5FD", "#DDD6FE"]
HEATMAP_CMAP = "RdBu_r"


def setup_plot_style():
    """Configure matplotlib/seaborn for a polished, dark-themed look."""
    plt.style.use("dark_background")

    plt.rcParams.update({
        # Figure
        "figure.facecolor": COLORS["background"],
        "figure.edgecolor": COLORS["background"],
        "figure.dpi": 120,
        "figure.figsize": (12, 6),

        # Axes
        "axes.facecolor": COLORS["surface"],
        "axes.edgecolor": COLORS["text_muted"],
        "axes.labelcolor": COLORS["text"],
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,

        # Grid
        "grid.color": "#334155",
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,

        # Text
        "text.color": COLORS["text"],
        "font.family": "sans-serif",
        "font.size": 11,

        # Ticks
        "xtick.color": COLORS["text_muted"],
        "ytick.color": COLORS["text_muted"],
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,

        # Legend
        "legend.facecolor": COLORS["surface"],
        "legend.edgecolor": COLORS["text_muted"],
        "legend.fontsize": 10,

        # Save
        "savefig.facecolor": COLORS["background"],
        "savefig.edgecolor": COLORS["background"],
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)


def save_figure(fig: plt.Figure, filename: str, tight: bool = True):
    """Save a matplotlib figure to the reports/figures directory."""
    path = get_figures_path() / filename
    if tight:
        fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    else:
        fig.savefig(path, facecolor=fig.get_facecolor())
    print(f"  📊 Figure saved: {path.name}")
    plt.close(fig)


# ============================================================
# Data Loading
# ============================================================

def load_raw_data(filename: str = "creditcard.csv") -> pd.DataFrame:
    """
    Load the raw credit card dataset.

    Parameters
    ----------
    filename : str
        Name of the CSV file in data/raw/.

    Returns
    -------
    pd.DataFrame
    """
    path = get_data_path(filename, subdir="raw")
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            f"Run 'python scripts/generate_synthetic_data.py' first."
        )
    df = pd.read_csv(path)
    print(f"  ✅ Loaded {df.shape[0]:,} rows × {df.shape[1]} columns from {path.name}")
    return df


def load_processed_data(filename: str = "creditcard_processed.csv") -> pd.DataFrame:
    """Load the processed credit card dataset."""
    path = get_data_path(filename, subdir="processed")
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {path}. "
            f"Run data_preprocessing.py first."
        )
    df = pd.read_csv(path)
    print(f"  ✅ Loaded {df.shape[0]:,} processed rows from {path.name}")
    return df


# ============================================================
# Display Helpers
# ============================================================

def print_section(title: str, char: str = "=", width: int = 60):
    """Print a formatted section header."""
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


def print_subsection(title: str):
    """Print a formatted subsection header."""
    print(f"\n  ── {title} {'─' * (50 - len(title))}")


def format_number(n: float, decimals: int = 2) -> str:
    """Format a number with commas and decimal places."""
    if abs(n) >= 1:
        return f"{n:,.{decimals}f}"
    return f"{n:.{decimals + 2}f}"


def print_dataframe_info(df: pd.DataFrame, name: str = "Dataset"):
    """Print a comprehensive overview of a DataFrame."""
    print_section(f"{name} Overview")
    print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    print(f"\n  Columns: {list(df.columns)}")
    print(f"\n  Data Types:\n{df.dtypes.value_counts().to_string()}")
    print(f"\n  Missing Values: {df.isnull().sum().sum()}")
    print(f"\n  Duplicate Rows: {df.duplicated().sum()}")
