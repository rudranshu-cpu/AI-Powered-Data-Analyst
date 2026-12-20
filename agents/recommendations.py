
# ==========================================
# AI BUSINESS RECOMMENDATIONS AGENT
# ==========================================

import pandas as pd
from agents.llm_provider import ask_ollama


def generate_business_recommendations(df):

    if df is None or df.empty:
        return "No dataset available for recommendations."

    try:
        # Dataset information
        rows, columns = df.shape

        # Statistical summary
        summary = df.describe(include="all").to_string()

        # Missing values
        missing = df.isnull().sum().to_string()

        # Sample data
        sample_data = df.head(10).to_string(index=False)

        # AI prompt
        prompt = f"""
You are a professional Business Intelligence
Analyst and Data Scientist.

Analyze the following dataset and generate
practical business recommendations.

DATASET INFORMATION:
Total Rows: {rows}
Total Columns: {columns}

COLUMN NAMES:
{list(df.columns)}

STATISTICAL SUMMARY:
{summary}

MISSING VALUES:
{missing}

SAMPLE DATA:
{sample_data}

YOUR TASK:

1. Give a brief business overview.
2. Identify important business trends.
3. Identify high-performing areas.
4. Identify low-performing areas.
5. Highlight potential business risks.
6. Find opportunities for business growth.
7. Suggest at least 5 actionable recommendations.
8. Explain how management can make better decisions.
9. Mention which additional data would improve
   the analysis.

IMPORTANT:
- Use actual information from the dataset.
- Do not invent numbers or facts.
- If information is unavailable, mention it.
- Keep recommendations practical and specific.
- Use clear professional language.

FORMAT:
Use headings, bullet points and numbered
recommendations.
"""

        # Generate AI recommendations
        response = ask_ollama(prompt)

        return response

    except Exception as e:

        return f"Recommendation Error: {str(e)}"
