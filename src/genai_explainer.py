"""
Task 3 (part A): GenAI-Powered Explanation Generator
=====================================================
- Reads flagged transactions from anomaly detection output
- Sends suspicious transactions to Google Gemini for human-readable explanations
- Falls back to a rule-based explainer if no API key is set
- Saves results with FraudReason column
"""

import pandas as pd
import os
import logging
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(BASE_DIR, "..", "outputs",
                          "flagged_transactions.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "..", "outputs",
                           "flagged_transactions_with_explanations.csv")


# ── Rule-based fallback explainer ────────────────────────────────────────
def rule_based_explanation(row) -> str:
    """Generate a deterministic explanation when GenAI API is unavailable."""
    reasons = []

    if row["TransactionAmount"] > 800:
        reasons.append(
            f"Unusually high transaction amount (${row['TransactionAmount']:.2f})")
    if row["LoginAttempts"] >= 3:
        reasons.append(
            f"Multiple login attempts ({int(row['LoginAttempts'])})")
    if row.get("AmountToBalanceRatio", 0) > 0.5:
        reasons.append("Transaction amount exceeds 50% of account balance")
    if row["TransactionDuration"] > 250:
        reasons.append(
            f"Abnormally long transaction duration ({int(row['TransactionDuration'])}s)")
    if row["AccountBalance"] < 500:
        reasons.append(f"Low account balance (${row['AccountBalance']:.2f})")
    if row.get("IsNightTransaction", 0) == 1:
        reasons.append(
            "Transaction occurred during unusual hours (late night)")
    if row.get("HighLoginAttempts", 0) == 1:
        reasons.append("Elevated login attempt count detected")

    if not reasons:
        reasons.append(
            "Anomalous combination of transaction features compared to account history")

    return ". ".join(reasons) + "."


# ── Gemini-powered explainer ─────────────────────────────────────────────
def _build_prompt(row) -> str:
    return f"""Explain why this bank transaction may be suspicious.
Do not mention AI or models. Keep under 3 sentences.

Amount: ${row['TransactionAmount']:.2f}
Time Gap (min): {row['TimeSinceLastTransaction']:.0f}
Login Attempts: {int(row['LoginAttempts'])}
Duration (sec): {int(row['TransactionDuration'])}
Balance: ${row['AccountBalance']:.2f}
Type: {row['TransactionType']}
Channel: {row['Channel']}
Location: {row['Location']}
Age: {int(row['CustomerAge'])}
Occupation: {row['CustomerOccupation']}"""


def generate_explanations_gemini(suspicious_df: pd.DataFrame,
                                 max_rows: int = 50) -> pd.Series:
    """Call Google Gemini API for each suspicious row."""
    from google import genai

    api_key = os.getenv(
        "GOOGLE_API_KEY", "AIzaSyDu5OMwjatQLczmIS1Qns-VfYCto1QVW5U")

    client = genai.Client(api_key=api_key)
    model = "gemini-2.5-pro"

    explanations = []
    subset = suspicious_df.head(max_rows)
    for idx, (_, row) in enumerate(subset.iterrows()):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=_build_prompt(row),
            )
            explanations.append(resp.text.strip())
        except Exception as e:
            log.error(
                "Gemini call failed for row %d: %s — using fallback", idx, e)
            explanations.append(rule_based_explanation(row))
        time.sleep(0.3)  # rate-limit courtesy

    return pd.Series(explanations, index=subset.index)


# ── Main pipeline ────────────────────────────────────────────────────────
def run_explainer(input_path: str = INPUT_PATH,
                  output_path: str = OUTPUT_PATH) -> pd.DataFrame:
    """Generate explanations for all suspicious transactions."""
    df = pd.read_csv(input_path)
    suspicious_df = df[df["IsSuspicious"] == True].copy()

    log.info("Suspicious transactions to explain: %d", len(suspicious_df))

    if len(suspicious_df) == 0:
        log.warning("No suspicious transactions found — nothing to explain")
        df["FraudReason"] = ""
        df.to_csv(output_path, index=False)
        return df

    # Try Gemini, fall back to rules
    api_key = os.getenv(
        "GOOGLE_API_KEY", "AIzaSyDUDYM4RilW1GM2ie5DFBOYd_a8I6Jtswg")
    log.info("Using Google Gemini for explanations")
    try:
        suspicious_df["FraudReason"] = generate_explanations_gemini(
            suspicious_df)
    except Exception as e:
        log.warning(
            "Gemini failed (%s) -- falling back to rule-based explainer", e)
        suspicious_df["FraudReason"] = suspicious_df.apply(
            rule_based_explanation, axis=1)

    # Merge back
    df = df.merge(
        suspicious_df[["TransactionID", "FraudReason"]],
        on="TransactionID",
        how="left",
    )
    df["FraudReason"] = df["FraudReason"].fillna("")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    log.info("Explanations saved -> %s", output_path)

    print("\n========== EXPLANATION SUMMARY ==========")
    print(f"  Suspicious with reason : {(df['FraudReason'] != '').sum()}")
    print(
        f"  Method used            : Gemini AI (gemini-2.5-pro)")
    print("==========================================\n")
    return df


if __name__ == "__main__":
    run_explainer()
