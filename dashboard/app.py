"""
Task 3 (part B): GenAI-Powered Contextual Dashboard
=====================================================
- Flask web app serving the fraud-detection dashboard
- REST API endpoints for filtering, searching, and charting
- Displays flagged transactions with AI-generated reasoning
- Supports filters by channel, transaction type, suspicious-only, date range
- Full-text search across all columns
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import os
import json

app = Flask(
    __name__,
    template_folder="templates",
    static_folder=os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "..", "outputs", "charts"),
    static_url_path="/charts",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "outputs",
                         "flagged_transactions_with_explanations.csv")


def _load_data() -> pd.DataFrame:
    """Load and lightly prepare the data for the dashboard."""
    df = pd.read_csv(DATA_PATH)
    df["TransactionDate"] = pd.to_datetime(
        df["TransactionDate"], errors="coerce")
    df["FraudReason"] = df["FraudReason"].fillna("")
    return df


# ── Main page ────────────────────────────────────────────────────────────
@app.route("/")
def home():
    df = _load_data()

    total_count = len(df)
    suspicious_count = int(df["IsSuspicious"].sum())
    genuine_count = total_count - suspicious_count
    total_amount = f"{df['TransactionAmount'].sum():,.2f}"
    flagged_amount = f"{df.loc[df['IsSuspicious'], 'TransactionAmount'].sum():,.2f}"

    # Unique filter options
    channels = sorted(df["Channel"].dropna().unique().tolist())
    txn_types = sorted(df["TransactionType"].dropna().unique().tolist())
    locations = sorted(df["Location"].dropna().unique().tolist())

    # Chart data: suspicious trend over time
    trend = (
        df[df["IsSuspicious"] == True]
        .groupby(df["TransactionDate"].dt.date)
        .size()
    )
    chart_labels = list(trend.index.astype(str))
    chart_values = [int(x) for x in trend.values]

    # Chart data: channel breakdown
    channel_counts = df[df["IsSuspicious"] == True].groupby("Channel").size()
    channel_labels = channel_counts.index.tolist()
    channel_values = [int(x) for x in channel_counts.values]

    # Chart data: transaction type breakdown
    type_counts = df.groupby("TransactionType")["IsSuspicious"].sum()
    type_labels = type_counts.index.tolist()
    type_values = [int(x) for x in type_counts.values]

    return render_template(
        "index.html",
        total_count=total_count,
        suspicious_count=suspicious_count,
        genuine_count=genuine_count,
        total_amount=total_amount,
        flagged_amount=flagged_amount,
        chart_labels=json.dumps(chart_labels),
        chart_values=json.dumps(chart_values),
        channel_labels=json.dumps(channel_labels),
        channel_values=json.dumps(channel_values),
        type_labels=json.dumps(type_labels),
        type_values=json.dumps(type_values),
        channels=channels,
        txn_types=txn_types,
        locations=locations,
    )


# ── API: filtered transaction table ─────────────────────────────────────
@app.route("/api/transactions")
def api_transactions():
    """Return filtered/searched transactions as JSON (for DataTables AJAX)."""
    df = _load_data()

    # Search
    search = request.args.get("search", "").strip().lower()
    if search:
        mask = df.apply(lambda row: row.astype(
            str).str.lower().str.contains(search).any(), axis=1)
        df = df[mask]

    # Filter: channel
    channel = request.args.get("channel", "")
    if channel:
        df = df[df["Channel"] == channel]

    # Filter: transaction type
    txn_type = request.args.get("txn_type", "")
    if txn_type:
        df = df[df["TransactionType"] == txn_type]

    # Filter: location
    location = request.args.get("location", "")
    if location:
        df = df[df["Location"] == location]

    # Filter: suspicious only
    suspicious_only = request.args.get("suspicious_only", "false")
    if suspicious_only == "true":
        df = df[df["IsSuspicious"] == True]

    # Filter: date range
    date_from = request.args.get("date_from", "")
    date_to = request.args.get("date_to", "")
    if date_from:
        df = df[df["TransactionDate"] >= pd.to_datetime(date_from)]
    if date_to:
        df = df[df["TransactionDate"] <= pd.to_datetime(date_to)]

    # Sort by anomaly score ascending (most suspicious first)
    df = df.sort_values("AnomalyScore", ascending=True)

    # Select columns for display
    display_cols = [
        "TransactionID", "AccountID", "TransactionAmount", "TransactionDate",
        "TransactionType", "Location", "Channel", "CustomerAge",
        "CustomerOccupation", "LoginAttempts", "AccountBalance",
        "AnomalyScore", "IsSuspicious", "FraudReason",
    ]
    subset = df[[c for c in display_cols if c in df.columns]].copy()
    subset["TransactionDate"] = subset["TransactionDate"].dt.strftime(
        "%Y-%m-%d %H:%M")
    subset["AnomalyScore"] = subset["AnomalyScore"].round(4)

    return jsonify({
        "recordsTotal": len(subset),
        "data": subset.values.tolist(),
        "columns": subset.columns.tolist(),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
