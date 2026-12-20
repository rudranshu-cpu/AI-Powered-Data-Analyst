
# ============================================================
# AI-POWERED ANOMALY DETECTION AGENT
# Pandas + NumPy + Scikit-learn + Ollama
# ============================================================

import pandas as pd
import numpy as np
import streamlit as st

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from agents.llm_provider import ask_ollama


# ============================================================
# 1. DETECT NUMERICAL ANOMALIES
# ============================================================

def detect_anomalies(df, contamination=0.05):

    if df is None or df.empty:
        return {
            "error": "No dataset available.",
            "anomalies": pd.DataFrame(),
            "anomaly_count": 0
        }

    try:

        numeric_df = df.select_dtypes(
            include=np.number
        ).copy()

        if numeric_df.empty:
            return {
                "error": "No numerical columns available.",
                "anomalies": pd.DataFrame(),
                "anomaly_count": 0
            }

        # Remove columns with constant or entirely missing values
        numeric_df = numeric_df.loc[
            :, numeric_df.nunique(dropna=True) > 1
        ]

        if numeric_df.empty:
            return {
                "error": "No useful numerical variation found.",
                "anomalies": pd.DataFrame(),
                "anomaly_count": 0
            }

        if len(df) < 10:
            return {
                "error": "At least 10 rows are recommended for anomaly detection.",
                "anomalies": pd.DataFrame(),
                "anomaly_count": 0
            }

        # Replace infinite values with missing values
        numeric_df = numeric_df.replace(
            [np.inf, -np.inf], np.nan
        )

        # Fill missing values using column medians
        imputer = SimpleImputer(strategy="median")

        processed_data = imputer.fit_transform(numeric_df)

        # Isolation Forest model
        model = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=42
        )

        predictions = model.fit_predict(processed_data)

        scores = model.decision_function(processed_data)

        # -1 = Anomaly, 1 = Normal
        results = df.copy()

        results["Anomaly_Status"] = np.where(
            predictions == -1,
            "Anomaly",
            "Normal"
        )

        results["Anomaly_Score"] = scores.round(4)

        anomalies = results[
            results["Anomaly_Status"] == "Anomaly"
        ].copy()

        return {
            "anomalies": anomalies,
            "all_results": results,
            "anomaly_count": len(anomalies),
            "normal_count": int((predictions == 1).sum()),
            "total_rows": len(df),
            "anomaly_percentage": round(
                len(anomalies) / len(df) * 100, 2
            ),
            "error": None
        }

    except Exception as e:

        return {
            "error": str(e),
            "anomalies": pd.DataFrame(),
            "anomaly_count": 0
        }


# ============================================================
# 2. GENERATE AI EXPLANATION USING OLLAMA
# ============================================================

def explain_anomalies_with_ai(anomaly_result):

    if anomaly_result.get("error"):
        return anomaly_result["error"]

    anomalies = anomaly_result["anomalies"]

    if anomalies.empty:
        return "No unusual records were detected."

    # Limit records sent to Ollama
    sample = anomalies.head(10).to_string(index=False)

    prompt = f"""
You are an expert Data Analyst and AI Business Analyst.

Explain the following anomaly detection results.

DATASET STATISTICS:

Total Records: {anomaly_result['total_rows']}

Anomalies Detected: {anomaly_result['anomaly_count']}

Normal Records: {anomaly_result['normal_count']}

Anomaly Percentage:
{anomaly_result['anomaly_percentage']}%

DETECTED UNUSUAL RECORDS:

{sample}

YOUR TASK:

1. Explain what anomalies were detected.
2. Identify unusual numerical patterns.
3. Explain possible business reasons.
4. Highlight potential financial or operational risks.
5. Suggest practical investigation steps.
6. Recommend actions to reduce these risks.

IMPORTANT:
- Do not assume every anomaly is an error or fraud.
- Do not invent explanations or business facts.
- Clearly distinguish observations from possible causes.
- Use simple professional language.
- Format the response using Markdown.
"""

    try:

        response = ask_ollama(prompt)

        if not response:
            return "Ollama returned an empty response."

        return response

    except Exception as e:

        return f"AI explanation unavailable: {str(e)}"


# ============================================================
# 3. COMPLETE ANOMALY DETECTION ANALYSIS
# ============================================================

def generate_anomaly_analysis(df, contamination=0.05):

    result = detect_anomalies(
        df,
        contamination=contamination
    )

    if result.get("error"):
        return result

    ai_explanation = explain_anomalies_with_ai(result)

    result["ai_explanation"] = ai_explanation

    return result


# ============================================================
# END OF ANOMALY DETECTION AGENT
# ============================================================

# ============================================================
# STEP 17.7: AI ANOMALY DETECTION
# ============================================================

st.divider()
st.header("🚨 AI-Powered Anomaly Detection")

st.write(
    "Identify unusual records and investigate abnormal "
    "patterns using Isolation Forest and Ollama AI."
)

contamination = st.slider(
    "Expected anomaly proportion",
    min_value=0.01,
    max_value=0.20,
    value=0.05,
    step=0.01,
    key="anomaly_contamination",
    help="This controls the estimated proportion of unusual records."
)

if st.button(
    "🔍 Detect Anomalies Using AI",
    key="run_anomaly_detection"
):

    try:

        with st.spinner(
            "Detecting unusual records and generating AI explanations..."
        ):

            anomaly_result = generate_anomaly_analysis(
                df,
                contamination=contamination
            )

            st.session_state[
                "anomaly_analysis_result"
            ] = anomaly_result

    except Exception as e:

        st.error(f"Anomaly detection failed: {e}")


anomaly_result = st.session_state.get(
    "anomaly_analysis_result"
)

if anomaly_result is not None:

    if anomaly_result.get("error"):

        st.warning(anomaly_result["error"])

    else:

        st.subheader("📊 Anomaly Detection Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Records",
            anomaly_result["total_rows"]
        )

        col2.metric(
            "Anomalies Detected",
            anomaly_result["anomaly_count"]
        )

        col3.metric(
            "Anomaly Percentage",
            f"{anomaly_result['anomaly_percentage']}%"
        )

        st.subheader("🚨 Detected Unusual Records")

        anomalies = anomaly_result["anomalies"]

        if not anomalies.empty:

            st.dataframe(
                anomalies,
                width="stretch"
            )

            anomaly_csv = anomalies.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="📥 Download Anomaly Records",
                data=anomaly_csv,
                file_name="detected_anomalies.csv",
                mime="text/csv",
                key="download_anomaly_records"
            )

        else:

            st.info("No unusual records were detected.")

        st.subheader("🧠 Ollama AI Anomaly Explanation")

        st.markdown(
            str(
                anomaly_result.get(
                    "ai_explanation",
                    "No AI explanation available."
                )
            )
        )


# ============================================================
# END ANOMALY DETECTION
# ============================================================

