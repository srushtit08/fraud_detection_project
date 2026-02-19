"""
Task 2: Anomaly Detection using Unsupervised ML
=================================================
- Loads clean/preprocessed transaction data
- Trains Isolation Forest (best suited for high-dim tabular anomaly detection)
- Also runs Local Outlier Factor for comparison
- Generates rich visualizations (matplotlib + seaborn):
    • Anomaly score distribution
    • 2-D PCA scatter of flagged vs normal
    • Feature importance / correlation heatmap
    • Box-plots of suspicious vs normal transactions
- Saves flagged dataset + model artifacts + charts to outputs/ and models/
"""

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import joblib
import logging
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server/CI

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "outputs", "clean_transactions.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "..", "outputs",
                           "flagged_transactions.csv")
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")
CHART_DIR = os.path.join(BASE_DIR, "..", "outputs", "charts")

# ── Feature columns used by all models ──────────────────────────────────
FEATURE_COLUMNS = [
    "TransactionAmount",
    "TransactionDuration",
    "LoginAttempts",
    "AccountBalance",
    "TimeSinceLastTransaction",
    "AmountToBalanceRatio",
    "HighLoginAttempts",
    "IsNightTransaction",
    "ChannelEncoded",
    "TransactionTypeEncoded",
]

CONTAMINATION = 0.03  # expected fraud rate


# ── Helpers ──────────────────────────────────────────────────────────────
def _ensure_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(CHART_DIR, exist_ok=True)


# ── Model training ──────────────────────────────────────────────────────
def train_isolation_forest(X_scaled: np.ndarray) -> IsolationForest:
    """Isolation Forest — best suited for high-dimensional tabular data.

    Why Isolation Forest?
    - Works well with mixed-scale numerical features
    - Does not require distance metrics (unlike DBSCAN)
    - Scales linearly with number of samples
    - Handles high-dimensional data without curse-of-dimensionality
    """
    model = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)
    log.info(
        "Isolation Forest trained (n_estimators=200, contamination=%.2f)", CONTAMINATION)
    return model


def run_lof_comparison(X_scaled: np.ndarray) -> np.ndarray:
    """Local Outlier Factor — used as a secondary cross-check."""
    lof = LocalOutlierFactor(
        n_neighbors=20,
        contamination=CONTAMINATION,
        novelty=False,
    )
    labels = lof.fit_predict(X_scaled)  # -1 = outlier, 1 = inlier
    n_outliers = (labels == -1).sum()
    log.info("LOF comparison: %d outliers detected", n_outliers)
    return labels


# ── Visualisations ──────────────────────────────────────────────────────
def plot_anomaly_score_distribution(df: pd.DataFrame):
    """Histogram of anomaly scores with threshold line."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df["AnomalyScore"], bins=80, color="#3498db",
            edgecolor="white", alpha=0.85)
    threshold = df.loc[df["IsSuspicious"], "AnomalyScore"].max()
    ax.axvline(threshold, color="#e74c3c", ls="--", lw=2,
               label=f"Threshold = {threshold:.4f}")
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Frequency")
    ax.set_title("Anomaly Score Distribution (Isolation Forest)")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(CHART_DIR, "anomaly_score_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("Saved -> %s", path)


def plot_pca_scatter(X_scaled: np.ndarray, labels: np.ndarray):
    """2-D PCA projection coloured by anomaly label."""
    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(10, 7))
    normal = labels == False  # noqa
    ax.scatter(X2[normal, 0], X2[normal, 1], s=8,
               alpha=0.4, c="#2ecc71", label="Normal")
    ax.scatter(X2[~normal, 0], X2[~normal, 1], s=30, alpha=0.9,
               c="#e74c3c", label="Suspicious", edgecolors="black", linewidths=0.5)
    ax.set_xlabel(f"PC-1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC-2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title("PCA Projection — Suspicious vs Normal Transactions")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(CHART_DIR, "pca_scatter.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("Saved -> %s", path)


def plot_feature_boxplots(df: pd.DataFrame):
    """Side-by-side box plots of key features: suspicious vs normal."""
    key_features = ["TransactionAmount", "TransactionDuration",
                    "LoginAttempts", "AccountBalance", "AmountToBalanceRatio"]
    plot_df = df.copy()
    plot_df["IsSuspicious"] = plot_df["IsSuspicious"].astype(str)
    fig, axes = plt.subplots(1, len(key_features), figsize=(22, 5))
    for ax, feat in zip(axes, key_features):
        sns.boxplot(
            data=plot_df, x="IsSuspicious", y=feat, hue="IsSuspicious", ax=ax,
            palette={"True": "#e74c3c", "False": "#2ecc71"},
            fliersize=2, legend=False,
        )
        ax.set_title(feat, fontsize=10)
        ax.set_xlabel("")
    fig.suptitle(
        "Feature Distribution — Suspicious (True) vs Normal (False)", fontsize=13)
    fig.tight_layout()
    path = os.path.join(CHART_DIR, "feature_boxplots.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("Saved -> %s", path)


def plot_correlation_heatmap(df: pd.DataFrame):
    """Correlation heatmap of selected features."""
    corr = df[FEATURE_COLUMNS].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    path = os.path.join(CHART_DIR, "correlation_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("Saved -> %s", path)


def plot_channel_fraud_bar(df: pd.DataFrame):
    """Bar chart showing fraud count by channel."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ct = df[df["IsSuspicious"]].groupby(
        "Channel").size().sort_values(ascending=False)
    ct.plot.bar(ax=ax, color=["#e74c3c", "#f39c12",
                "#3498db"], edgecolor="white")
    ax.set_title("Suspicious Transactions by Channel")
    ax.set_ylabel("Count")
    ax.set_xlabel("")
    plt.xticks(rotation=0)
    fig.tight_layout()
    path = os.path.join(CHART_DIR, "channel_fraud_bar.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("Saved -> %s", path)


# ── Main pipeline ───────────────────────────────────────────────────────
def run_anomaly_detection(data_path: str = DATA_PATH,
                          output_path: str = OUTPUT_PATH) -> pd.DataFrame:
    """Full anomaly-detection pipeline; returns flagged DataFrame."""
    _ensure_dirs()

    # Load cleaned data
    df = pd.read_csv(data_path)
    log.info("Loaded %d rows for anomaly detection", len(df))

    # Prepare feature matrix
    X = df[FEATURE_COLUMNS].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── 1. Isolation Forest (primary model) ──
    iso_model = train_isolation_forest(X_scaled)
    df["AnomalyScore"] = iso_model.decision_function(X_scaled)
    df["IsSuspicious"] = iso_model.predict(X_scaled) == -1  # True = anomaly

    # ── 2. LOF cross-check ──
    lof_labels = run_lof_comparison(X_scaled)
    df["LOF_Outlier"] = lof_labels == -1

    # Consensus flag: flagged by both models
    df["ConsensusFlag"] = df["IsSuspicious"] & df["LOF_Outlier"]

    # ── Save model artifacts ──
    joblib.dump(iso_model, os.path.join(MODEL_DIR, "isolation_forest.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    log.info("Model artefacts saved -> models/")

    # ── Generate all visualisations ──
    plot_anomaly_score_distribution(df)
    plot_pca_scatter(X_scaled, df["IsSuspicious"].values)
    plot_feature_boxplots(df)
    plot_correlation_heatmap(df)
    plot_channel_fraud_bar(df)

    # ── Save flagged dataset ──
    df.to_csv(output_path, index=False)
    log.info("Flagged dataset saved -> %s", output_path)

    # ── Summary ──
    suspicious = df["IsSuspicious"].sum()
    consensus = df["ConsensusFlag"].sum()
    print("\n========== ANOMALY DETECTION SUMMARY ==========")
    print(f"  Total transactions   : {len(df)}")
    print(
        f"  Isolation Forest hits: {suspicious}  ({100*suspicious/len(df):.2f}%)")
    print(f"  LOF hits             : {(df['LOF_Outlier']).sum()}")
    print(f"  Consensus (both)     : {consensus}")
    print(f"  Charts saved to      : {CHART_DIR}")
    print("=================================================\n")
    return df


if __name__ == "__main__":
    run_anomaly_detection()
