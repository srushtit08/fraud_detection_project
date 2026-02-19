"""
Task 5: Final Integration & Testing — Master Runner
=====================================================
Runs the entire fraud-detection system end-to-end,
validates outputs at each stage, and launches the dashboard.
"""

from src.automation import generate_excel_report, generate_alerts
from src.genai_explainer import run_explainer
from src.anomaly_model import run_anomaly_detection
from src.load_data import run_preprocessing
import sys
import os
import time

# Ensure src/ is on the path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))


def main():
    print("=" * 60)
    print("  FRAUD DETECTION SYSTEM — FULL INTEGRATION RUN")
    print("=" * 60)
    start = time.time()

    # ── Stage 1: Data Preprocessing ──
    print("\n[1/5] Running data preprocessing...")
    clean_df = run_preprocessing()
    assert len(clean_df) > 0, "Preprocessing produced empty DataFrame"
    assert "TimeSinceLastTransaction" in clean_df.columns
    assert "KnownSafe" in clean_df.columns
    print(f"      ✓ {len(clean_df)} rows preprocessed\n")

    # ── Stage 2: Anomaly Detection ──
    print("[2/5] Running anomaly detection...")
    flagged_df = run_anomaly_detection()
    assert "IsSuspicious" in flagged_df.columns
    assert "AnomalyScore" in flagged_df.columns
    suspicious_count = flagged_df["IsSuspicious"].sum()
    print(f"      ✓ {suspicious_count} suspicious transactions flagged\n")

    # ── Stage 3: GenAI Explanations ──
    print("[3/5] Generating fraud explanations...")
    explained_df = run_explainer()
    assert "FraudReason" in explained_df.columns
    explained_count = (explained_df["FraudReason"] != "").sum()
    print(f"      ✓ {explained_count} explanations generated\n")

    # ── Stage 4: Report Generation ──
    print("[4/5] Generating Excel reports & alerts...")
    report_path = generate_excel_report(explained_df)
    generate_alerts(explained_df)
    print(f"      ✓ Report saved: {report_path}\n")

    # ── Stage 5: Validation ──
    print("[5/5] Running validation checks...")
    _validate_outputs()

    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print(f"  ALL STAGES COMPLETE — {elapsed:.1f}s elapsed")
    print("  Run  'python dashboard/app.py'  to launch the dashboard")
    print("=" * 60)


def _validate_outputs():
    """Check that all expected output files exist and are non-empty."""
    import pandas as pd

    project_root = os.path.join(BASE_DIR)
    expected_files = [
        "outputs/clean_transactions.csv",
        "outputs/flagged_transactions.csv",
        "outputs/flagged_transactions_with_explanations.csv",
        "models/isolation_forest.pkl",
        "models/scaler.pkl",
        "outputs/charts/anomaly_score_distribution.png",
        "outputs/charts/pca_scatter.png",
        "outputs/charts/feature_boxplots.png",
        "outputs/charts/correlation_heatmap.png",
        "outputs/charts/channel_fraud_bar.png",
    ]

    all_ok = True
    for rel_path in expected_files:
        full_path = os.path.join(project_root, rel_path)
        if os.path.exists(full_path) and os.path.getsize(full_path) > 0:
            print(f"      ✓ {rel_path}")
        else:
            print(f"      ✗ MISSING: {rel_path}")
            all_ok = False

    # Validate flagged CSV has correct columns
    flagged_path = os.path.join(
        project_root, "outputs", "flagged_transactions_with_explanations.csv")
    if os.path.exists(flagged_path):
        df = pd.read_csv(flagged_path)
        required_cols = ["TransactionID", "AnomalyScore",
                         "IsSuspicious", "FraudReason"]
        for col in required_cols:
            if col in df.columns:
                print(f"      ✓ Column '{col}' present")
            else:
                print(f"      ✗ Column '{col}' MISSING")
                all_ok = False

    if all_ok:
        print("\n      All validation checks passed!")
    else:
        print("\n      ⚠ Some checks failed — review output above")


if __name__ == "__main__":
    main()
