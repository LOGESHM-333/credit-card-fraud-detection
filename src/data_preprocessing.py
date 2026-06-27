#!/usr/bin/env python3
# ============================================================
# data_preprocessing.py — Data Cleaning & Feature Engineering
# Credit Card Fraud Detection Project
# ============================================================
"""
Handles the full data preprocessing pipeline:
  1. Data quality checks (missing values, duplicates)
  2. Outlier detection and treatment
  3. Feature engineering (time features, amount transforms)
  4. Feature scaling (RobustScaler)
  5. Train-test split with stratification
  6. SMOTE-Tomek resampling for training data
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import (
    load_raw_data,
    get_data_path,
    print_section,
    print_subsection,
    format_number,
)


# ============================================================
# 1. Data Quality Checks
# ============================================================

def check_data_quality(df: pd.DataFrame) -> dict:
    """
    Perform comprehensive data quality checks.

    Returns a dict summarizing issues found.
    """
    print_section("Data Quality Assessment")
    report = {}

    # --- Missing Values ---
    print_subsection("Missing Values")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({"Count": missing, "Percent": missing_pct})
    missing_df = missing_df[missing_df["Count"] > 0]

    if len(missing_df) > 0:
        print(missing_df.to_string())
        report["missing_cols"] = missing_df.index.tolist()
    else:
        print("  ✅ No missing values found.")
        report["missing_cols"] = []

    # --- Duplicates ---
    print_subsection("Duplicate Records")
    n_duplicates = df.duplicated().sum()
    print(f"  Duplicate rows: {n_duplicates:,} ({n_duplicates / len(df) * 100:.3f}%)")
    report["n_duplicates"] = n_duplicates

    # --- Class Distribution ---
    print_subsection("Class Distribution (Target Variable)")
    class_counts = df["Class"].value_counts()
    class_pct = (class_counts / len(df) * 100).round(3)
    for cls, count in class_counts.items():
        label = "Legitimate" if cls == 0 else "Fraudulent"
        print(f"  Class {cls} ({label}): {count:,} ({class_pct[cls]}%)")
    report["class_counts"] = class_counts.to_dict()
    report["imbalance_ratio"] = class_counts[0] / class_counts[1]
    print(f"  Imbalance ratio: {report['imbalance_ratio']:.0f}:1")

    # --- Data Types ---
    print_subsection("Data Types")
    print(f"  Float64 columns: {(df.dtypes == 'float64').sum()}")
    print(f"  Int64 columns: {(df.dtypes == 'int64').sum()}")
    print(f"  Object columns: {(df.dtypes == 'object').sum()}")

    # --- Basic Statistics ---
    print_subsection("Amount Statistics")
    amt = df["Amount"]
    print(f"  Min:    ${amt.min():,.2f}")
    print(f"  Max:    ${amt.max():,.2f}")
    print(f"  Mean:   ${amt.mean():,.2f}")
    print(f"  Median: ${amt.median():,.2f}")
    print(f"  Std:    ${amt.std():,.2f}")

    return report


# ============================================================
# 2. Data Cleaning
# ============================================================

def clean_data(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    """
    Clean the dataset: handle missing values, remove duplicates,
    and treat outliers in Amount.
    """
    print_section("Data Cleaning")
    df_clean = df.copy()
    n_original = len(df_clean)

    # --- Handle Missing Values ---
    if report["missing_cols"]:
        print_subsection("Handling Missing Values")
        for col in report["missing_cols"]:
            if df_clean[col].dtype in ["float64", "int64"]:
                median_val = df_clean[col].median()
                df_clean[col].fillna(median_val, inplace=True)
                print(f"  Filled '{col}' with median: {median_val:.4f}")
            else:
                mode_val = df_clean[col].mode()[0]
                df_clean[col].fillna(mode_val, inplace=True)
                print(f"  Filled '{col}' with mode: {mode_val}")
    else:
        print("  ✅ No missing values to handle.")

    # --- Remove Duplicates ---
    print_subsection("Removing Duplicates")
    if report["n_duplicates"] > 0:
        df_clean = df_clean.drop_duplicates().reset_index(drop=True)
        n_removed = n_original - len(df_clean)
        print(f"  Removed {n_removed:,} duplicate rows.")
    else:
        print("  ✅ No duplicates to remove.")

    # --- Outlier Treatment (Amount) ---
    print_subsection("Outlier Detection & Treatment (Amount)")
    Q1 = df_clean["Amount"].quantile(0.25)
    Q3 = df_clean["Amount"].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    n_outliers = ((df_clean["Amount"] < lower) | (df_clean["Amount"] > upper)).sum()
    pct_outliers = n_outliers / len(df_clean) * 100
    print(f"  IQR range: [{lower:.2f}, {upper:.2f}]")
    print(f"  Outliers detected: {n_outliers:,} ({pct_outliers:.2f}%)")

    # Cap outliers instead of removing (preserve fraud cases)
    df_clean["Amount"] = df_clean["Amount"].clip(lower=max(0, lower), upper=upper)
    print(f"  ✅ Outliers capped at [{max(0, lower):.2f}, {upper:.2f}]")

    print(f"\n  Final shape: {df_clean.shape[0]:,} rows × {df_clean.shape[1]} columns")
    return df_clean


# ============================================================
# 3. Feature Engineering
# ============================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features to enhance model performance.

    New features:
    - Hour: Hour of day derived from Time (cyclic)
    - Hour_Sin, Hour_Cos: Cyclic encoding of hour
    - Amount_Log: Log-transformed amount
    - Amount_Bin: Categorical binning of amount
    - V_magnitude: L2 norm of top PCA features
    """
    print_section("Feature Engineering")
    df_eng = df.copy()

    # --- Time → Hour of Day ---
    print_subsection("Time-Based Features")
    # Time is in seconds from first transaction; assume 2-day span
    df_eng["Hour"] = (df_eng["Time"] / 3600).astype(int) % 24
    # Cyclic encoding for hour (captures midnight-noon continuity)
    df_eng["Hour_Sin"] = np.sin(2 * np.pi * df_eng["Hour"] / 24).round(6)
    df_eng["Hour_Cos"] = np.cos(2 * np.pi * df_eng["Hour"] / 24).round(6)
    print(f"  Created: Hour, Hour_Sin, Hour_Cos")

    # --- Amount Transformations ---
    print_subsection("Amount Transformations")
    # Log transform (handle zeros)
    df_eng["Amount_Log"] = np.log1p(df_eng["Amount"]).round(6)
    print(f"  Created: Amount_Log (log1p transform)")

    # Binned amount
    bins = [0, 5, 25, 100, 500, float("inf")]
    labels = [0, 1, 2, 3, 4]  # micro, small, medium, large, very_large
    df_eng["Amount_Bin"] = pd.cut(
        df_eng["Amount"], bins=bins, labels=labels, include_lowest=True
    ).astype(int)
    print(f"  Created: Amount_Bin (5 bins: micro/small/medium/large/very_large)")

    # --- PCA Feature Interactions ---
    print_subsection("PCA Feature Interactions")
    # L2 norm of top discriminative V-features
    top_v = ["V1", "V3", "V4", "V7", "V10", "V12", "V14", "V16", "V17"]
    df_eng["V_Magnitude"] = np.sqrt(
        (df_eng[top_v] ** 2).sum(axis=1)
    ).round(6)
    print(f"  Created: V_Magnitude (L2 norm of top V-features)")

    # Product of two most discriminative features
    df_eng["V14_V12"] = (df_eng["V14"] * df_eng["V12"]).round(6)
    df_eng["V4_V11"] = (df_eng["V4"] * df_eng["V11"]).round(6)
    print(f"  Created: V14_V12, V4_V11 (interaction terms)")

    total_new = 8  # Hour, Hour_Sin, Hour_Cos, Amount_Log, Amount_Bin, V_Magnitude, V14_V12, V4_V11
    print(f"\n  ✅ Total new features created: {total_new}")
    print(f"  New shape: {df_eng.shape[0]:,} rows × {df_eng.shape[1]} columns")

    return df_eng


# ============================================================
# 4. Feature Scaling
# ============================================================

def scale_features(df: pd.DataFrame) -> tuple:
    """
    Scale numerical features using RobustScaler.

    Returns
    -------
    tuple : (scaled_df, scaler, feature_columns, target_column)
    """
    print_section("Feature Scaling")
    df_scaled = df.copy()

    # Columns to scale (Amount and Time — V-features already PCA-transformed)
    cols_to_scale = ["Amount", "Time", "Amount_Log", "V_Magnitude",
                     "V14_V12", "V4_V11"]

    scaler = RobustScaler()
    df_scaled[cols_to_scale] = scaler.fit_transform(df_scaled[cols_to_scale])
    print(f"  ✅ Scaled {len(cols_to_scale)} features with RobustScaler")
    print(f"  Scaled columns: {cols_to_scale}")

    # Define feature and target columns
    target_col = "Class"
    drop_cols = [target_col, "Hour"]  # Drop raw Hour (keep sin/cos)
    feature_cols = [c for c in df_scaled.columns if c not in drop_cols]

    print(f"  Feature columns: {len(feature_cols)}")
    print(f"  Target column: {target_col}")

    return df_scaled, scaler, feature_cols, target_col


# ============================================================
# 5. Train-Test Split
# ============================================================

def split_data(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Split data into training and testing sets with stratification.

    Returns
    -------
    tuple : (X_train, X_test, y_train, y_test)
    """
    print_section("Train-Test Split")

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    print(f"  Training set: {X_train.shape[0]:,} samples")
    print(f"  Testing set:  {X_test.shape[0]:,} samples")
    print(f"  Train fraud rate: {y_train.mean() * 100:.3f}%")
    print(f"  Test fraud rate:  {y_test.mean() * 100:.3f}%")

    return X_train, X_test, y_train, y_test


# ============================================================
# 6. Resampling (SMOTE-Tomek)
# ============================================================

def resample_training_data(X_train, y_train, random_state: int = 42):
    """
    Apply SMOTE-Tomek to balance the training set.
    Only applied to training data to prevent data leakage.

    Returns
    -------
    tuple : (X_resampled, y_resampled)
    """
    from imblearn.combine import SMOTETomek
    from imblearn.over_sampling import SMOTE

    print_section("Resampling Training Data (SMOTE-Tomek)")
    print(f"  Before: {len(y_train):,} samples")
    print(f"    Class 0: {(y_train == 0).sum():,}")
    print(f"    Class 1: {(y_train == 1).sum():,}")

    smote_tomek = SMOTETomek(
        smote=SMOTE(sampling_strategy=0.5, random_state=random_state),
        random_state=random_state,
    )

    X_resampled, y_resampled = smote_tomek.fit_resample(X_train, y_train)

    print(f"\n  After SMOTE-Tomek:")
    print(f"    Total: {len(y_resampled):,} samples")
    print(f"    Class 0: {(y_resampled == 0).sum():,}")
    print(f"    Class 1: {(y_resampled == 1).sum():,}")
    print(f"    New ratio: 1:{(y_resampled == 0).sum() / (y_resampled == 1).sum():.1f}")

    return X_resampled, y_resampled


# ============================================================
# Full Preprocessing Pipeline
# ============================================================

def preprocess_data(save_processed: bool = True) -> dict:
    """
    Run the complete preprocessing pipeline.

    Returns a dict with all processed data artifacts.
    """
    print_section("CREDIT CARD FRAUD DETECTION — DATA PREPROCESSING", char="=")

    # 1. Load data
    df = load_raw_data()

    # 2. Quality checks
    report = check_data_quality(df)

    # 3. Clean data
    df_clean = clean_data(df, report)

    # 4. Feature engineering
    df_eng = engineer_features(df_clean)

    # 5. Scale features
    df_scaled, scaler, feature_cols, target_col = scale_features(df_eng)

    # 6. Save processed data
    if save_processed:
        processed_dir = get_data_path("", subdir="processed").parent
        processed_dir.mkdir(parents=True, exist_ok=True)
        save_path = processed_dir / "creditcard_processed.csv"
        df_scaled.to_csv(save_path, index=False)
        print(f"\n  💾 Processed data saved to: {save_path.name}")

    # 7. Train-test split
    X_train, X_test, y_train, y_test = split_data(
        df_scaled, feature_cols, target_col
    )

    # 8. Resample training data
    X_train_res, y_train_res = resample_training_data(X_train, y_train)

    print_section("PREPROCESSING COMPLETE", char="=")
    print(f"  Ready for model training!")

    return {
        "df_raw": df,
        "df_clean": df_clean,
        "df_engineered": df_eng,
        "df_scaled": df_scaled,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_resampled": X_train_res,
        "y_train_resampled": y_train_res,
        "quality_report": report,
    }


if __name__ == "__main__":
    result = preprocess_data()
    print(f"\n  Keys available: {list(result.keys())}")
