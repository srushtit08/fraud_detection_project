"""
Task 5: Automated Test Suite for Fraud Detection System
========================================================
Tests each component independently and together to validate:
  - Data preprocessing correctness
  - Anomaly detection model output
  - GenAI explainer output
  - Report generation
  - End-to-end integration
"""

import pytest
import pandas as pd
import numpy as np
import os
import sys

# Ensure src/ is importable
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
sys.path.insert(0, BASE_DIR)

RAW_CSV = os.path.join(BASE_DIR, "data", "transactions.csv")
CLEAN_CSV = os.path.join(BASE_DIR, "outputs", "clean_transactions.csv")
FLAGGED_CSV = os.path.join(BASE_DIR, "outputs", "flagged_transactions.csv")
EXPLAINED_CSV = os.path.join(
    BASE_DIR, "outputs", "flagged_transactions_with_explanations.csv")


# ═══════════════════════════════════════════════════════════
# Task 1 Tests — Data Preprocessing
# ═══════════════════════════════════════════════════════════
class TestPreprocessing:

    def test_raw_data_exists(self):
        assert os.path.exists(RAW_CSV), "Raw data file not found"

    def test_load_and_clean(self):
        from src.load_data import load_raw_data, clean_data
        df = load_raw_data(RAW_CSV)
        assert len(df) > 0, "Raw data is empty"
        cleaned = clean_data(df)
        assert len(cleaned) > 0, "Cleaning removed all rows"
        assert cleaned["TransactionAmount"].min() >= 0.01
        assert cleaned["TransactionDuration"].min() >= 1

    def test_feature_engineering(self):
        from src.load_data import load_raw_data, clean_data, engineer_features
        df = load_raw_data(RAW_CSV)
        df = clean_data(df)
        df = engineer_features(df)
        expected_cols = [
            "TimeSinceLastTransaction", "AmountToBalanceRatio",
            "HighLoginAttempts", "TransactionHour",
            "IsNightTransaction", "ChannelEncoded", "TransactionTypeEncoded",
        ]
        for col in expected_cols:
            assert col in df.columns, f"Missing engineered feature: {col}"

    def test_safe_transaction_filter(self):
        from src.load_data import run_preprocessing
        import tempfile
        out = os.path.join(tempfile.gettempdir(), "test_clean.csv")
        df = run_preprocessing(RAW_CSV, out)
        assert "KnownSafe" in df.columns
        safe_count = df["KnownSafe"].sum()
        assert safe_count >= 0
        os.remove(out)

    def test_no_missing_values_in_key_columns(self):
        from src.load_data import run_preprocessing
        import tempfile
        out = os.path.join(tempfile.gettempdir(), "test_clean2.csv")
        df = run_preprocessing(RAW_CSV, out)
        key_cols = ["TransactionAmount", "TransactionDuration",
                    "LoginAttempts", "AccountBalance"]
        for col in key_cols:
            assert df[col].isnull().sum() == 0, f"Missing values in {col}"
        os.remove(out)


# ═══════════════════════════════════════════════════════════
# Task 2 Tests — Anomaly Detection
# ═══════════════════════════════════════════════════════════
class TestAnomalyDetection:

    @pytest.fixture(autouse=True)
    def _ensure_clean_data(self):
        """Make sure preprocessed data exists before running anomaly tests."""
        if not os.path.exists(CLEAN_CSV):
            from src.load_data import run_preprocessing
            run_preprocessing()

    def test_model_runs(self):
        from src.anomaly_model import run_anomaly_detection
        import tempfile
        out = os.path.join(tempfile.gettempdir(), "test_flagged.csv")
        df = run_anomaly_detection(CLEAN_CSV, out)
        assert "AnomalyScore" in df.columns
        assert "IsSuspicious" in df.columns
        assert df["IsSuspicious"].sum() > 0, "No anomalies detected"
        os.remove(out)

    def test_anomaly_scores_range(self):
        from src.anomaly_model import run_anomaly_detection
        import tempfile
        out = os.path.join(tempfile.gettempdir(), "test_flagged2.csv")
        df = run_anomaly_detection(CLEAN_CSV, out)
        # Isolation Forest decision_function returns values around 0
        assert df["AnomalyScore"].min() < 0
        assert df["AnomalyScore"].max() > 0
        os.remove(out)

    def test_model_artifacts_saved(self):
        from src.anomaly_model import run_anomaly_detection
        import tempfile
        out = os.path.join(tempfile.gettempdir(), "test_flagged3.csv")
        run_anomaly_detection(CLEAN_CSV, out)
        model_path = os.path.join(BASE_DIR, "models", "isolation_forest.pkl")
        scaler_path = os.path.join(BASE_DIR, "models", "scaler.pkl")
        assert os.path.exists(model_path), "Model pickle not saved"
        assert os.path.exists(scaler_path), "Scaler pickle not saved"
        os.remove(out)

    def test_charts_generated(self):
        chart_dir = os.path.join(BASE_DIR, "outputs", "charts")
        if not os.path.exists(chart_dir):
            from src.anomaly_model import run_anomaly_detection
            run_anomaly_detection()
        expected_charts = [
            "anomaly_score_distribution.png",
            "pca_scatter.png",
            "feature_boxplots.png",
            "correlation_heatmap.png",
        ]
        for chart in expected_charts:
            path = os.path.join(chart_dir, chart)
            assert os.path.exists(path), f"Chart missing: {chart}"


# ═══════════════════════════════════════════════════════════
# Task 3 Tests — GenAI Explainer
# ═══════════════════════════════════════════════════════════
class TestExplainer:

    @pytest.fixture(autouse=True)
    def _ensure_flagged_data(self):
        if not os.path.exists(FLAGGED_CSV):
            if not os.path.exists(CLEAN_CSV):
                from src.load_data import run_preprocessing
                run_preprocessing()
            from src.anomaly_model import run_anomaly_detection
            run_anomaly_detection()

    def test_rule_based_explainer(self):
        from src.genai_explainer import rule_based_explanation
        row = pd.Series({
            "TransactionAmount": 1200,
            "LoginAttempts": 5,
            "AmountToBalanceRatio": 0.8,
            "TransactionDuration": 300,
            "AccountBalance": 200,
            "IsNightTransaction": 1,
            "HighLoginAttempts": 1,
        })
        explanation = rule_based_explanation(row)
        assert len(explanation) > 10, "Explanation too short"
        assert "." in explanation, "Explanation should contain sentences"

    def test_explainer_pipeline(self):
        from src.genai_explainer import run_explainer
        import tempfile
        out = os.path.join(tempfile.gettempdir(), "test_explained.csv")
        df = run_explainer(FLAGGED_CSV, out)
        assert "FraudReason" in df.columns
        # At least some suspicious rows should have explanations
        suspicious = df[df["IsSuspicious"] == True]
        if len(suspicious) > 0:
            with_reason = (suspicious["FraudReason"] != "").sum()
            assert with_reason > 0, "No explanations generated for suspicious transactions"
        os.remove(out)


# ═══════════════════════════════════════════════════════════
# Task 4 Tests — Automation & Reports
# ═══════════════════════════════════════════════════════════
class TestAutomation:

    def test_excel_report_generation(self):
        from src.automation import generate_excel_report
        # Create a minimal test DataFrame
        df = pd.DataFrame({
            "TransactionID": ["TX1", "TX2", "TX3"],
            "AccountID": ["AC1", "AC2", "AC3"],
            "TransactionAmount": [100, 900, 50],
            "TransactionDate": ["2023-01-01", "2023-01-02", "2023-01-03"],
            "TransactionType": ["Debit", "Credit", "Debit"],
            "Location": ["NYC", "LA", "NYC"],
            "Channel": ["ATM", "Online", "Branch"],
            "CustomerAge": [30, 45, 22],
            "CustomerOccupation": ["Engineer", "Doctor", "Student"],
            "LoginAttempts": [1, 5, 1],
            "AccountBalance": [5000, 200, 3000],
            "AnomalyScore": [0.1, -0.3, 0.2],
            "IsSuspicious": [False, True, False],
            "FraudReason": ["", "High amount with low balance", ""],
        })
        path = generate_excel_report(df)
        assert os.path.exists(path), "Excel report not created"
        assert os.path.getsize(path) > 0, "Excel report is empty"

    def test_alerts_run_without_error(self):
        from src.automation import generate_alerts
        df = pd.DataFrame({
            "TransactionID": ["TX1"],
            "AccountID": ["AC1"],
            "TransactionAmount": [800],
            "Channel": ["ATM"],
            "Location": ["NYC"],
            "LoginAttempts": [4],
            "IsSuspicious": [True],
            "FraudReason": ["Test reason"],
        })
        # Should not raise
        generate_alerts(df)


# ═══════════════════════════════════════════════════════════
# Task 5 Tests — Integration
# ═══════════════════════════════════════════════════════════
class TestIntegration:

    def test_end_to_end_data_flow(self):
        """Verify the full pipeline produces valid final output."""
        from src.load_data import run_preprocessing
        from src.anomaly_model import run_anomaly_detection
        from src.genai_explainer import run_explainer
        import tempfile

        clean_out = os.path.join(tempfile.gettempdir(), "int_clean.csv")
        flag_out = os.path.join(tempfile.gettempdir(), "int_flagged.csv")
        explain_out = os.path.join(tempfile.gettempdir(), "int_explained.csv")

        df1 = run_preprocessing(RAW_CSV, clean_out)
        df2 = run_anomaly_detection(clean_out, flag_out)
        df3 = run_explainer(flag_out, explain_out)

        # Final output should have all key columns
        assert "TransactionID" in df3.columns
        assert "AnomalyScore" in df3.columns
        assert "IsSuspicious" in df3.columns
        assert "FraudReason" in df3.columns

        # Row count should be preserved
        assert len(df1) == len(df2) == len(df3)

        # Clean up
        for f in [clean_out, flag_out, explain_out]:
            if os.path.exists(f):
                os.remove(f)

    def test_suspicious_count_reasonable(self):
        """Suspicious transactions should be a small percentage."""
        from src.load_data import run_preprocessing
        from src.anomaly_model import run_anomaly_detection
        import tempfile

        clean_out = os.path.join(tempfile.gettempdir(), "int2_clean.csv")
        flag_out = os.path.join(tempfile.gettempdir(), "int2_flagged.csv")

        run_preprocessing(RAW_CSV, clean_out)
        df = run_anomaly_detection(clean_out, flag_out)

        fraud_pct = 100 * df["IsSuspicious"].sum() / len(df)
        assert fraud_pct < 10, f"Fraud rate {fraud_pct:.1f}% seems too high"
        assert fraud_pct > 0, "No fraud detected at all"

        for f in [clean_out, flag_out]:
            if os.path.exists(f):
                os.remove(f)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
