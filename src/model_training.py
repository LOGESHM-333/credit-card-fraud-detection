#!/usr/bin/env python3
# ============================================================
# model_training.py — Machine Learning Model Training Pipeline
# Credit Card Fraud Detection Project
# ============================================================
"""
Trains and evaluates multiple classification models for
fraud detection, with proper handling of class imbalance.

Models:
  1. Logistic Regression (baseline)
  2. Decision Tree
  3. Random Forest
  4. XGBoost
  5. SVM (Linear Kernel)
"""

import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import (
    get_models_path, print_section, print_subsection,
)


# ============================================================
# Model Definitions
# ============================================================

def get_models(imbalance_ratio: float = 577.0, random_state: int = 42) -> dict:
    """
    Return a dict of model name → (model_instance, description).

    Parameters
    ----------
    imbalance_ratio : float
        Ratio of majority to minority class for scale_pos_weight.
    random_state : int
        Random seed for reproducibility.
    """
    models = {
        "Logistic Regression": (
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=random_state,
                solver="lbfgs",
                n_jobs=-1,
            ),
            "Baseline linear model with balanced class weights"
        ),

        "Decision Tree": (
            DecisionTreeClassifier(
                class_weight="balanced",
                max_depth=12,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=random_state,
            ),
            "Interpretable tree with depth limit to prevent overfitting"
        ),

        "Random Forest": (
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            ),
            "Ensemble of 200 trees with balanced weights"
        ),

        "XGBoost": (
            XGBClassifier(
                n_estimators=300,
                max_depth=8,
                learning_rate=0.1,
                scale_pos_weight=imbalance_ratio * 0.5,
                eval_metric="aucpr",
                use_label_encoder=False,
                random_state=random_state,
                n_jobs=-1,
                tree_method="hist",
            ),
            "Gradient boosting optimized for PR-AUC with pos weight scaling"
        ),

        "SVM (Linear)": (
            CalibratedClassifierCV(
                LinearSVC(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=random_state,
                    dual=True,
                ),
                cv=3,
            ),
            "Linear SVM with Platt scaling for probability calibration"
        ),
    }

    return models


# ============================================================
# Training Pipeline
# ============================================================

def train_model(
    name: str,
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Tuple[object, float]:
    """
    Train a single model and return (fitted_model, training_time).
    """
    print(f"\n  🔧 Training: {name}...")
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    print(f"     ✅ Completed in {elapsed:.1f}s")
    return model, elapsed


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_train_resampled: pd.DataFrame = None,
    y_train_resampled: pd.Series = None,
    imbalance_ratio: float = 577.0,
    save_models: bool = True,
) -> dict:
    """
    Train all models and return results dict.

    Uses resampled data for models that benefit from it,
    and original + class_weight for others.

    Parameters
    ----------
    X_train : pd.DataFrame
        Original (imbalanced) training features.
    y_train : pd.Series
        Original training labels.
    X_train_resampled : pd.DataFrame, optional
        SMOTE-resampled training features.
    y_train_resampled : pd.Series, optional
        SMOTE-resampled training labels.
    imbalance_ratio : float
        Class imbalance ratio.
    save_models : bool
        Whether to save trained models to disk.

    Returns
    -------
    dict : {model_name: {"model": fitted_model, "time": seconds}}
    """
    print_section("MODEL TRAINING", char="=")

    models = get_models(imbalance_ratio)
    results = {}

    # Decide which training set to use per model
    # Models with class_weight use original; others use resampled
    use_resampled = {"SVM (Linear)"}

    for name, (model, description) in models.items():
        print_subsection(f"{name}")
        print(f"  📝 {description}")

        if name in use_resampled and X_train_resampled is not None:
            X_tr, y_tr = X_train_resampled, y_train_resampled
            print(f"  📊 Using SMOTE-resampled data ({len(y_tr):,} samples)")
        else:
            X_tr, y_tr = X_train, y_train
            print(f"  📊 Using original data with class weights ({len(y_tr):,} samples)")

        fitted_model, elapsed = train_model(name, model, X_tr, y_tr)

        results[name] = {
            "model": fitted_model,
            "time": elapsed,
            "description": description,
        }

    # Save best model placeholder (will be updated after evaluation)
    if save_models:
        models_dir = get_models_path()
        for name, info in results.items():
            safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            path = models_dir / f"{safe_name}.joblib"
            joblib.dump(info["model"], path)
            print(f"  💾 Saved: {path.name}")

    print_section("TRAINING COMPLETE")
    print(f"  ✅ Trained {len(results)} models")

    # Training time summary
    print(f"\n  {'Model':<25} {'Time (s)':>10}")
    print(f"  {'─'*25} {'─'*10}")
    for name, info in results.items():
        print(f"  {name:<25} {info['time']:>10.1f}")

    return results


if __name__ == "__main__":
    from src.data_preprocessing import preprocess_data
    data = preprocess_data()
    results = train_all_models(
        X_train=data["X_train"],
        y_train=data["y_train"],
        X_train_resampled=data["X_train_resampled"],
        y_train_resampled=data["y_train_resampled"],
        imbalance_ratio=data["quality_report"]["imbalance_ratio"],
    )
