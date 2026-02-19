"""
Task 4: Workflow Automation
============================
- Automates the full data pipeline (preprocess -> detect -> explain)
- Generates Excel exception reports for flagged transactions
- Can be scheduled via Windows Task Scheduler, cron, or run manually
- Sends console alerts for critical findings
"""

import pandas as pd
import os
import logging
import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "outputs")
REPORT_DIR = os.path.join(OUTPUT_DIR, "reports")


def run_full_pipeline():
    """Execute the entire fraud-detection pipeline end-to-end."""
    from load_data import run_preprocessing
    from anomaly_model import run_anomaly_detection
    from genai_explainer import run_explainer

    log.info("=" * 60)
    log.info("  AUTOMATED PIPELINE STARTED  %s",
             datetime.datetime.now().isoformat())
    log.info("=" * 60)

    # Step 1 — Preprocessing
    log.info(">> Step 1: Data Preprocessing")
    clean_df = run_preprocessing()

    # Step 2 — Anomaly Detection
    log.info(">> Step 2: Anomaly Detection")
    flagged_df = run_anomaly_detection()

    # Step 3 — GenAI Explanations
    log.info(">> Step 3: Generating Explanations")
    explained_df = run_explainer()

    # Step 4 — Generate reports & alerts
    log.info(">> Step 4: Generating Reports & Alerts")
    report_path = generate_excel_report(explained_df)
    generate_alerts(explained_df)

    log.info("=" * 60)
    log.info("  PIPELINE COMPLETE — Report: %s", report_path)
    log.info("=" * 60)
    return explained_df


def generate_excel_report(df: pd.DataFrame) -> str:
    """
    Generate a professional Excel report with multiple sheets:
      1. Executive Summary
      2. Flagged Transactions (suspicious only with reasons)
      3. Full Transaction Log
      4. Statistics by Channel / Location / Type
    """
    os.makedirs(REPORT_DIR, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"fraud_report_{timestamp}.xlsx"
    filepath = os.path.join(REPORT_DIR, filename)

    suspicious = df[df["IsSuspicious"] == True].copy()

    with pd.ExcelWriter(filepath, engine="openpyxl") as writer:

        # ── Sheet 1: Executive Summary ──
        summary_data = {
            "Metric": [
                "Report Generated",
                "Total Transactions",
                "Suspicious Transactions",
                "Genuine Transactions",
                "Fraud Rate (%)",
                "Total Transaction Volume ($)",
                "Suspicious Transaction Volume ($)",
                "Average Suspicious Amount ($)",
                "Most Common Fraud Channel",
                "Most Common Fraud Location",
            ],
            "Value": [
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                len(df),
                len(suspicious),
                len(df) - len(suspicious),
                f"{100 * len(suspicious) / len(df):.2f}" if len(df) > 0 else "0",
                f"{df['TransactionAmount'].sum():,.2f}",
                f"{suspicious['TransactionAmount'].sum():,.2f}" if len(
                    suspicious) > 0 else "0",
                f"{suspicious['TransactionAmount'].mean():,.2f}" if len(
                    suspicious) > 0 else "0",
                suspicious["Channel"].mode()[0] if len(
                    suspicious) > 0 else "N/A",
                suspicious["Location"].mode()[0] if len(
                    suspicious) > 0 else "N/A",
            ],
        }
        pd.DataFrame(summary_data).to_excel(
            writer, sheet_name="Executive Summary", index=False)

        # ── Sheet 2: Flagged Transactions ──
        flag_cols = [
            "TransactionID", "AccountID", "TransactionAmount",
            "TransactionDate", "TransactionType", "Location",
            "Channel", "CustomerAge", "CustomerOccupation",
            "LoginAttempts", "AccountBalance", "AnomalyScore",
        ]
        if "FraudReason" in suspicious.columns:
            flag_cols.append("FraudReason")
        suspicious[flag_cols].to_excel(
            writer, sheet_name="Flagged Transactions", index=False)

        # ── Sheet 3: Full Transaction Log ──
        df.to_excel(writer, sheet_name="All Transactions", index=False)

        # ── Sheet 4: Channel Statistics ──
        channel_stats = df.groupby("Channel").agg(
            Total=("TransactionID", "count"),
            Suspicious=("IsSuspicious", "sum"),
            Avg_Amount=("TransactionAmount", "mean"),
            Total_Amount=("TransactionAmount", "sum"),
        ).round(2)
        channel_stats["Fraud_Rate_%"] = (
            100 * channel_stats["Suspicious"] / channel_stats["Total"]
        ).round(2)
        channel_stats.to_excel(writer, sheet_name="Channel Stats")

        # ── Sheet 5: Location Statistics ──
        loc_stats = df.groupby("Location").agg(
            Total=("TransactionID", "count"),
            Suspicious=("IsSuspicious", "sum"),
            Avg_Amount=("TransactionAmount", "mean"),
        ).round(2)
        loc_stats["Fraud_Rate_%"] = (
            100 * loc_stats["Suspicious"] / loc_stats["Total"]
        ).round(2)
        loc_stats = loc_stats.sort_values("Suspicious", ascending=False)
        loc_stats.to_excel(writer, sheet_name="Location Stats")

    log.info("Excel report saved -> %s", filepath)
    return filepath


def generate_alerts(df: pd.DataFrame):
    """
    Print console alerts for high-priority findings.
    In production this could send emails, Slack messages, etc.
    """
    suspicious = df[df["IsSuspicious"] == True]

    if len(suspicious) == 0:
        log.info("No suspicious transactions detected — no alerts.")
        return

    print("\n" + "!" * 60)
    print("  ALERT: %d SUSPICIOUS TRANSACTIONS DETECTED" % len(suspicious))
    print("!" * 60)

    # High-value alerts
    high_value = suspicious[suspicious["TransactionAmount"] > 500]
    if len(high_value) > 0:
        print(
            f"\n  HIGH-VALUE ALERTS ({len(high_value)} transactions > $500):")
        for _, row in high_value.head(10).iterrows():
            reason = row.get("FraudReason", "")
            print(f"    - {row['TransactionID']}: ${row['TransactionAmount']:.2f} "
                  f"| {row['Channel']} | {row['Location']}")
            if reason:
                print(f"      Reason: {reason[:100]}")

    # Multiple login attempts
    multi_login = suspicious[suspicious["LoginAttempts"] >= 3]
    if len(multi_login) > 0:
        print(
            f"\n  BRUTE-FORCE RISK ({len(multi_login)} with >=3 login attempts):")
        for _, row in multi_login.head(5).iterrows():
            print(f"    - {row['TransactionID']}: {int(row['LoginAttempts'])} attempts "
                  f"| Acct: {row['AccountID']}")

    print("\n" + "!" * 60 + "\n")

    # Save alert summary to text file
    alert_path = os.path.join(REPORT_DIR, "latest_alerts.txt")
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(alert_path, "w", encoding="utf-8") as f:
        f.write(
            f"FRAUD DETECTION ALERT -- {datetime.datetime.now().isoformat()}\n")
        f.write(f"{'='*50}\n")
        f.write(f"Total suspicious: {len(suspicious)}\n")
        f.write(f"High-value (>$500): {len(high_value)}\n")
        f.write(f"Multi-login risk (>=3): {len(multi_login)}\n\n")
        for _, row in suspicious.head(20).iterrows():
            f.write(f"{row['TransactionID']} | ${row['TransactionAmount']:.2f} | "
                    f"{row['Channel']} | {row['Location']} | "
                    f"Logins: {int(row['LoginAttempts'])}\n")
            reason = row.get("FraudReason", "")
            if reason:
                f.write(f"  -> {reason[:150]}\n")
    log.info("Alert file saved -> %s", alert_path)


if __name__ == "__main__":
    run_full_pipeline()
