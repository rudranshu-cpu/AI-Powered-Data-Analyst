
# ============================================================
# AUTOMATED DATA ANALYSIS AGENT
# Pandas + NumPy + Ollama AI Integration
# ============================================================

import pandas as pd
import numpy as np

from agents.recommendations import generate_business_recommendations
from agents.llm_provider import ask_ollama


# ============================================================
# 1. GENERATE DATASET PROFILE
# ============================================================

def generate_dataset_profile(df):

    if df is None or df.empty:
        return {"error": "No data available."}

    profile = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "data_types": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": {},
        "categorical_summary": {}
    }

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns

    if len(numeric_columns) > 0:
        profile["numeric_summary"] = (
            df[numeric_columns].describe().round(2).to_dict()
        )

    for column in categorical_columns:
        profile["categorical_summary"][column] = (
            df[column].value_counts().head(10).to_dict()
        )

    return profile


# ============================================================
# 2. DETECT DATA PATTERNS
# ============================================================

def detect_data_patterns(df):

    patterns = []

    if df is None or df.empty:
        return ["No data available for pattern detection."]

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    # Numeric patterns
    for column in numeric_columns:

        mean_value = df[column].mean()
        max_value = df[column].max()
        min_value = df[column].min()

        patterns.append(
            f"{column}: Average={mean_value:.2f}, "
            f"Maximum={max_value}, Minimum={min_value}"
        )

        if df[column].nunique() <= 1:
            patterns.append(
                f"{column}: This column has constant values."
            )

    # Categorical patterns
    for column in categorical_columns:

        if not df[column].dropna().empty:

            top_value = df[column].mode()

            if not top_value.empty:

                patterns.append(
                    f"{column}: Most frequent value is "
                    f"{top_value.iloc[0]}"
                )

    # Missing values
    missing = df.isnull().sum()

    for column, count in missing.items():

        if count > 0:

            percentage = (count / len(df)) * 100

            patterns.append(
                f"{column}: {count} missing values "
                f"({percentage:.2f}%)."
            )

    # Duplicate detection
    duplicates = df.duplicated().sum()

    if duplicates > 0:

        patterns.append(
            f"Dataset contains {duplicates} duplicate rows."
        )

    # Correlation detection
    if len(numeric_columns) >= 2:

        correlation = df[numeric_columns].corr()

        for i in range(len(correlation.columns)):

            for j in range(i + 1, len(correlation.columns)):

                value = correlation.iloc[i, j]

                if pd.notna(value) and abs(value) >= 0.7:

                    patterns.append(
                        f"Strong correlation detected between "
                        f"{correlation.columns[i]} and "
                        f"{correlation.columns[j]}: {value:.2f}"
                    )

    return patterns


# ============================================================
# 3. OLLAMA-POWERED AUTOMATED ANALYSIS
# ============================================================

def generate_automated_analysis(df):

    if df is None or df.empty:
        return "No dataset available for automated analysis."

    try:

        profile = generate_dataset_profile(df)

        patterns = detect_data_patterns(df)

        # Limit data sent to the AI model
        sample_data = df.head(5).to_string(index=False)

        prompt = f"""
You are an expert Data Analyst and Business Intelligence expert.

Analyze the following dataset and provide detailed,
professional, actionable insights.

DATASET PROFILE:

Total Rows: {profile['rows']}
Total Columns: {profile['columns']}

Column Names:
{profile['column_names']}

Data Types:
{profile['data_types']}

Missing Values:
{profile['missing_values']}

Duplicate Rows:
{profile['duplicate_rows']}

Numerical Summary:
{profile['numeric_summary']}

Categorical Summary:
{profile['categorical_summary']}

DETECTED DATA PATTERNS:

{chr(10).join(patterns)}

SAMPLE DATA:

{sample_data}

YOUR TASK:

1. Provide a dataset overview.
2. Identify important numerical trends.
3. Explain categorical patterns.
4. Identify unusual observations and possible anomalies.
5. Explain important correlations.
6. Identify data quality problems.
7. Provide actionable business insights.
8. Suggest useful visualizations.
9. Recommend improvements to the dataset.
10. Give a professional conclusion.

IMPORTANT:
- Use only information supported by the supplied dataset.
- Do not invent statistics or values.
- Clearly mention when information is insufficient.
- Use professional Markdown formatting.
- Explain findings in simple language.

Generate a detailed automated analysis report.
"""

        # Call local Ollama model
        ai_result = ask_ollama(prompt)

        if not ai_result:
            return "Ollama returned an empty response."

        return ai_result

    except Exception as e:

        return (
            "Automated AI Analysis failed.\n\n"
            f"Error: {str(e)}\n\n"
            "Please check whether Ollama is running "
            "and the configured model is available."
        )



# ============================================================
# 4. GENERATE COMPLETE AI ANALYSIS
# ============================================================

def generate_complete_analysis(df):

    if df is None or df.empty:
        return {
            "error": "No dataset available."
        }

    try:

        # Dataset profiling
        profile = generate_dataset_profile(df)

        # Pattern detection
        patterns = detect_data_patterns(df)

        # Ollama automated analysis
        ai_analysis = generate_automated_analysis(df)

        # Existing Ollama business recommendation agent
        business_recommendations = (
            generate_business_recommendations(df)
        )

        return {
            "dataset_profile": profile,
            "detected_patterns": patterns,
            "ai_analysis": ai_analysis,
            "business_recommendations": business_recommendations
        }

    except Exception as e:

        return {
            "error": str(e)
        }


# ============================================================
# END OF AUTOMATED ANALYSIS AGENT
# ============================================================
