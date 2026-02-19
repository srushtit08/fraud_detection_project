"""
Task 1: Data Collection & Preprocessing
=========================================
- Loads raw transaction CSV
- Cleans and validates data (missing values, type fixes, outlier caps)
- Engineers features useful for anomaly detection
- Applies basic rules to filter out known-safe transactions
- Saves cleaned dataset to outputs/clean_transactions.csv
"""

import pandas as pd
import numpy as np
import os
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE_DIR, "..", "data", "transactions.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "..", "outputs", "clean_transactions.csv")


def load_raw_data(path: str = RAW_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset."""
    df = pd.read_csv(path)
    log.info("Loaded %d rows x %d cols from %s", *df.shape, path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate the raw dataframe."""

    # --- Drop exact duplicate rows ---
    before = len(df)
    df = df.drop_duplicates()
    log.info("Dropped %d duplicate rows", before - len(df))

    # --- Convert date columns ---
    df["TransactionDate"] = pd.to_datetime(
        df["TransactionDate"], format="%d-%m-%Y %H:%M", errors="coerce"
    )
    df["PreviousTransactionDate"] = pd.to_datetime(
        df["PreviousTransactionDate"], format="%d-%m-%Y %H:%M", errors="coerce"
    )

    # --- Handle missing values ---
    # Fill missing numeric columns with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            log.info("Filled %s missing values in '%s' with median %.2f",
                     df[col].isnull().sum(), col, median_val)

    # Fill missing categorical columns with mode
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)

    # Drop rows where both dates are missing (cannot compute time features)
    df = df.dropna(subset=["TransactionDate"])

    # --- Clamp outliers ---
    # Cap TransactionAmount at 99.5th percentile
    cap_amt = df["TransactionAmount"].quantile(0.995)
    df["TransactionAmount"] = df["TransactionAmount"].clip(upper=cap_amt)

    # Cap TransactionDuration at 99.5th percentile
    cap_dur = df["TransactionDuration"].quantile(0.995)
    df["TransactionDuration"] = df["TransactionDuration"].clip(upper=cap_dur)

    # Fix negative or zero values
    df["TransactionAmount"] = df["TransactionAmount"].clip(lower=0.01)
    df["TransactionDuration"] = df["TransactionDuration"].clip(lower=1)
    df["LoginAttempts"] = df["LoginAttempts"].clip(lower=1)

    log.info("Data cleaning complete — %d rows remain", len(df))
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features for anomaly detection."""

    # Time since last transaction (in minutes)
    df["TimeSinceLastTransaction"] = (
        (df["TransactionDate"] - df["PreviousTransactionDate"])
        .abs()
        .dt.total_seconds() / 60
    )

    # Transaction-to-balance ratio (higher = riskier)
    df["AmountToBalanceRatio"] = (
        df["TransactionAmount"] / df["AccountBalance"].clip(lower=1)
    )

    # High-login flag
    df["HighLoginAttempts"] = (df["LoginAttempts"] >= 3).astype(int)

    # Hour of transaction (late-night = riskier)
    df["TransactionHour"] = df["TransactionDate"].dt.hour
    df["IsNightTransaction"] = df["TransactionHour"].apply(
        lambda h: 1 if h < 6 or h >= 23 else 0
    )

    # Channel encoding (numeric)
    channel_map = {"ATM": 0, "Online": 1, "Branch": 2}
    df["ChannelEncoded"] = df["Channel"].map(channel_map).fillna(1).astype(int)

    # Transaction type encoding
    df["TransactionTypeEncoded"] = (
        df["TransactionType"] == "Credit").astype(int)

    log.info("Feature engineering complete — %d total columns", len(df.columns))
    return df


def filter_safe_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply basic business rules to mark transactions that are clearly safe.
    These will still remain in the dataset but are tagged so the ML model
    can focus on uncertain transactions.

    Rules for 'known safe':
      1. Amount < 50 AND single login attempt AND via Branch
      2. Balance > 5000 AND amount < 100 AND daytime transaction
    """
    safe_rule_1 = (
        (df["TransactionAmount"] < 50)
        & (df["LoginAttempts"] == 1)
        & (df["Channel"] == "Branch")
    )

    safe_rule_2 = (
        (df["AccountBalance"] > 5000)
        & (df["TransactionAmount"] < 100)
        & (df["IsNightTransaction"] == 0)
    )

    df["KnownSafe"] = (safe_rule_1 | safe_rule_2).astype(int)

    safe_count = df["KnownSafe"].sum()
    log.info("Marked %d / %d transactions as known-safe (%.1f%%)",
             safe_count, len(df), 100 * safe_count / len(df))
    return df


def run_preprocessing(raw_path: str = RAW_PATH,
                      output_path: str = OUTPUT_PATH) -> pd.DataFrame:
    """Full preprocessing pipeline — returns cleaned DataFrame."""
    df = load_raw_data(raw_path)
    df = clean_data(df)
    df = engineer_features(df)
    df = filter_safe_transactions(df)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    log.info("Saved clean dataset -> %s", output_path)

    # Print summary
    print("\n========== PREPROCESSING SUMMARY ==========")
    print(f"  Total rows        : {len(df)}")
    print(f"  Total columns     : {len(df.columns)}")
    print(f"  Known-safe txns   : {df['KnownSafe'].sum()}")
    print(f"  Missing values    : {df.isnull().sum().sum()}")
    print(
        f"  Date range        : {df['TransactionDate'].min()} -> {df['TransactionDate'].max()}")
    print("============================================\n")
    return df


if __name__ == "__main__":
    run_preprocessing()
