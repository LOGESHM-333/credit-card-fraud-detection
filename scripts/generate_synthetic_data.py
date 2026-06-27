#!/usr/bin/env python3
# ============================================================
# generate_synthetic_data.py
# Generates a synthetic credit card fraud dataset matching
# the Kaggle ULB schema (V1-V28, Time, Amount, Class).
# ============================================================
"""
Generates a synthetic dataset that mimics the Kaggle Credit Card
Fraud Detection dataset structure. The synthetic data preserves:
  - 284,807 total transactions
  - ~0.17% fraud rate (492 fraudulent transactions)
  - 28 PCA-transformed features (V1-V28)
  - Time (seconds from first transaction, spanning ~2 days)
  - Amount (transaction amount in EUR)
  - Class (0 = legitimate, 1 = fraud)

The distributions are designed to approximate the real dataset's
statistical properties for demonstration purposes.
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path


def generate_synthetic_creditcard_data(
    n_samples: int = 284807,
    fraud_ratio: float = 0.00172,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic credit card fraud dataset.

    Parameters
    ----------
    n_samples : int
        Total number of transactions to generate.
    fraud_ratio : float
        Proportion of fraudulent transactions (default ~0.17%).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: Time, V1-V28, Amount, Class
    """
    rng = np.random.RandomState(random_state)

    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    print(f"Generating {n_samples:,} transactions...")
    print(f"  Legitimate: {n_legit:,} ({(1 - fraud_ratio) * 100:.2f}%)")
    print(f"  Fraudulent: {n_fraud:,} ({fraud_ratio * 100:.3f}%)")

    # ---- Time Feature ----
    # Spans ~2 days (172,800 seconds), with two peaks (day/night pattern)
    time_legit = rng.exponential(scale=80000, size=n_legit)
    time_legit = np.clip(time_legit, 0, 172792)
    time_fraud = rng.uniform(0, 172792, size=n_fraud)

    # ---- PCA Features V1-V28 ----
    # Legitimate: centered near 0 with varying spreads
    # Fraudulent: shifted means on key features (V1-V7, V10-V14, V16-V18)
    v_features_legit = {}
    v_features_fraud = {}

    # Feature-specific parameters: (legit_mean, legit_std, fraud_mean, fraud_std)
    feature_params = {
        "V1":  (0.0, 1.9,  -4.5, 3.5),
        "V2":  (0.0, 1.7,   2.8, 3.0),
        "V3":  (0.0, 1.5,  -5.0, 3.8),
        "V4":  (0.0, 1.4,   3.5, 2.5),
        "V5":  (0.0, 1.4,  -2.0, 2.8),
        "V6":  (0.0, 1.3,  -1.5, 2.5),
        "V7":  (0.0, 1.2,  -3.0, 3.0),
        "V8":  (0.0, 1.2,   0.5, 4.0),
        "V9":  (0.0, 1.1,  -2.5, 2.0),
        "V10": (0.0, 1.1,  -4.0, 3.0),
        "V11": (0.0, 1.0,   2.5, 2.5),
        "V12": (0.0, 1.0,  -5.5, 4.0),
        "V13": (0.0, 1.0,   0.2, 1.5),
        "V14": (0.0, 1.0,  -6.0, 4.5),
        "V15": (0.0, 1.0,   0.1, 1.2),
        "V16": (0.0, 0.9,  -3.5, 3.0),
        "V17": (0.0, 0.8,  -4.0, 3.5),
        "V18": (0.0, 0.8,  -2.0, 2.5),
        "V19": (0.0, 0.8,   0.3, 1.8),
        "V20": (0.0, 0.7,   0.2, 1.5),
        "V21": (0.0, 0.7,   0.5, 3.0),
        "V22": (0.0, 0.7,   0.0, 1.0),
        "V23": (0.0, 0.6,   0.1, 1.5),
        "V24": (0.0, 0.6,   0.0, 0.8),
        "V25": (0.0, 0.5,   0.0, 0.7),
        "V26": (0.0, 0.5,   0.0, 0.8),
        "V27": (0.0, 0.4,   0.5, 2.0),
        "V28": (0.0, 0.3,   0.3, 1.5),
    }

    for feat, (lm, ls, fm, fs) in feature_params.items():
        v_features_legit[feat] = rng.normal(lm, ls, size=n_legit)
        v_features_fraud[feat] = rng.normal(fm, fs, size=n_fraud)

    # ---- Amount Feature ----
    # Legitimate: log-normal distribution (most small, some large)
    amount_legit = rng.lognormal(mean=3.5, sigma=1.8, size=n_legit)
    amount_legit = np.clip(amount_legit, 0, 25691)
    amount_legit = np.round(amount_legit, 2)

    # Fraudulent: bimodal — small test transactions + larger fraud
    n_small_fraud = int(n_fraud * 0.4)
    n_large_fraud = n_fraud - n_small_fraud
    amount_fraud_small = rng.uniform(0.5, 10.0, size=n_small_fraud)
    amount_fraud_large = rng.lognormal(mean=5.0, sigma=1.0, size=n_large_fraud)
    amount_fraud = np.concatenate([amount_fraud_small, amount_fraud_large])
    rng.shuffle(amount_fraud)
    amount_fraud = np.clip(amount_fraud, 0, 25691)
    amount_fraud = np.round(amount_fraud, 2)

    # ---- Assemble Legitimate DataFrame ----
    legit_data = {"Time": time_legit, **v_features_legit, "Amount": amount_legit}
    df_legit = pd.DataFrame(legit_data)
    df_legit["Class"] = 0

    # ---- Assemble Fraud DataFrame ----
    fraud_data = {"Time": time_fraud, **v_features_fraud, "Amount": amount_fraud}
    df_fraud = pd.DataFrame(fraud_data)
    df_fraud["Class"] = 1

    # ---- Combine and Shuffle ----
    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # Sort by Time (as in original dataset)
    df = df.sort_values("Time").reset_index(drop=True)

    # Round V-features
    v_cols = [f"V{i}" for i in range(1, 29)]
    df[v_cols] = df[v_cols].round(6)

    # Ensure correct column order
    columns = ["Time"] + v_cols + ["Amount", "Class"]
    df = df[columns]

    return df


def main():
    """Generate and save the synthetic dataset."""
    # Determine project root (two levels up from scripts/)
    project_root = Path(__file__).resolve().parent.parent
    raw_data_dir = project_root / "data" / "raw"
    raw_data_dir.mkdir(parents=True, exist_ok=True)

    output_path = raw_data_dir / "creditcard.csv"

    # Check if file already exists
    if output_path.exists():
        print(f"Dataset already exists at: {output_path}")
        response = input("Overwrite? (y/n): ").strip().lower()
        if response != "y":
            print("Aborted. Using existing dataset.")
            return

    # Generate
    df = generate_synthetic_creditcard_data()

    # Save
    df.to_csv(output_path, index=False)
    file_size_mb = output_path.stat().st_size / (1024 * 1024)

    print(f"\n{'='*60}")
    print(f"Dataset saved to: {output_path}")
    print(f"File size: {file_size_mb:.1f} MB")
    print(f"Shape: {df.shape}")
    print(f"\nClass distribution:")
    print(df["Class"].value_counts().to_string())
    print(f"\nSample statistics:")
    print(df.describe().round(2).to_string())
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
