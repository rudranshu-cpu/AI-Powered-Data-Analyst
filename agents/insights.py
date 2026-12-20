
import pandas as pd

from agents.llm_provider import ask_ollama


def generate_insights(df):

    insights = []

    if df is None or df.empty:
        return "No data available for analysis."

    # ==================================
    # 1. DATASET OVERVIEW
    # ==================================

    insights.append(
        f"Dataset contains {len(df)} rows "
        f"and {len(df.columns)} columns."
    )

    # ==================================
    # 2. MISSING VALUES
    # ==================================

    missing = df.isnull().sum().sum()

    insights.append(
        f"Total missing values: {missing}"
    )

    # ==================================
    # 3. DUPLICATE RECORDS
    # ==================================

    duplicates = df.duplicated().sum()

    insights.append(
        f"Duplicate records: {duplicates}"
    )

    # ==================================
    # 4. NUMERICAL ANALYSIS
    # ==================================

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    for col in numeric_columns:

        insights.append(
            f"{col}: Average = {df[col].mean():.2f}, "
            f"Maximum = {df[col].max()}, "
            f"Minimum = {df[col].min()}."
        )

        # IQR outlier detection
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = (
            (df[col] < lower) |
            (df[col] > upper)
        ).sum()

        insights.append(
            f"{col}: {outliers} potential outliers detected."
        )

    # ==================================
    # 5. CATEGORICAL ANALYSIS
    # ==================================

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for col in categorical_columns:

        if not df[col].dropna().empty:

            top_value = df[col].mode().iloc[0]

            insights.append(
                f"{col}: Most frequent value is {top_value}."
            )

    # ==================================
    # 6. AI-POWERED ANALYSIS
    # ==================================

    statistical_report = "\n".join(insights)

    sample_data = df.head(10).to_string(
        index=False
    )

    prompt = f"""
You are an expert Data Analyst and Business Intelligence consultant.

Analyze the following dataset information.

STATISTICAL REPORT:
{statistical_report}

DATASET SAMPLE:
{sample_data}

YOUR TASK:

1. Explain the dataset in simple language.
2. Identify meaningful patterns and trends.
3. Explain important numerical findings.
4. Identify possible business opportunities.
5. Highlight potential data quality issues.
6. Provide five actionable recommendations.

RULES:
- Use only the supplied information.
- Never invent numerical results.
- Clearly mention limitations.
- Use professional headings and bullet points.

Generate a professional analysis report.
"""

    ai_response = ask_ollama(prompt)

    if ai_response.startswith("Ollama Error:"):
        raise RuntimeError(ai_response)

    # ==================================
    # 7. FINAL REPORT
    # ==================================

    final_report = f"""
# DATASET STATISTICAL ANALYSIS

{statistical_report}

# AI-GENERATED BUSINESS INSIGHTS

{ai_response}
"""

    return final_report
