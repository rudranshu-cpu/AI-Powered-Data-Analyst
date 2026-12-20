
# ============================================================
# BUSINESS DECISION SUPPORT AGENT
# Step 18.1 - AI-Powered Data Analyst
# ============================================================

import pandas as pd
import numpy as np


def find_column(df, keywords):
    """Find a matching column using common business keywords."""

    for column in df.columns:
        name = str(column).lower().replace("_", " ")

        if any(keyword in name for keyword in keywords):
            return column

    return None


def analyze_business_performance(df):

    if df is None or df.empty:
        return {
            "status": "error",
            "message": "Please upload a dataset containing records."
        }

    try:
        # ----------------------------------------------------
        # DETECT IMPORTANT BUSINESS COLUMNS
        # ----------------------------------------------------

        revenue_col = find_column(
            df, ["revenue", "sales", "amount", "total"]
        )

        profit_col = find_column(
            df, ["profit", "net income", "earnings"]
        )

        quantity_col = find_column(
            df, ["quantity", "units sold", "units"]
        )

        date_col = find_column(
            df, ["date", "order date", "transaction date"]
        )

        category_col = find_column(
            df, ["category", "product", "segment", "region"]
        )

        # ----------------------------------------------------
        # BUSINESS KPIs
        # ----------------------------------------------------

        kpis = {
            "Total Records": int(len(df)),
            "Total Columns": int(len(df.columns)),
            "Missing Values": int(df.isnull().sum().sum()),
            "Duplicate Records": int(df.duplicated().sum())
        }

        if revenue_col:
            revenue = pd.to_numeric(
                df[revenue_col], errors="coerce"
            ).dropna()

            if not revenue.empty:
                kpis["Total Revenue"] = round(
                    float(revenue.sum()), 2
                )
                kpis["Average Revenue"] = round(
                    float(revenue.mean()), 2
                )
                kpis["Highest Revenue"] = round(
                    float(revenue.max()), 2
                )
                kpis["Lowest Revenue"] = round(
                    float(revenue.min()), 2
                )

        if profit_col:
            profit = pd.to_numeric(
                df[profit_col], errors="coerce"
            ).dropna()

            if not profit.empty:
                kpis["Total Profit"] = round(
                    float(profit.sum()), 2
                )

        if quantity_col:
            quantity = pd.to_numeric(
                df[quantity_col], errors="coerce"
            ).dropna()

            if not quantity.empty:
                kpis["Total Quantity"] = round(
                    float(quantity.sum()), 2
                )

        # ----------------------------------------------------
        # BUSINESS RISKS
        # ----------------------------------------------------

        risks = []

        missing_percentage = (
            df.isnull().sum().sum() / (df.shape[0] * df.shape[1])
        ) * 100

        if missing_percentage > 10:
            risks.append(
                f"High data-quality risk: {missing_percentage:.1f}% "
                "of dataset values are missing."
            )

        duplicate_percentage = (
            df.duplicated().sum() / len(df)
        ) * 100

        if duplicate_percentage > 5:
            risks.append(
                f"Duplicate records account for "
                f"{duplicate_percentage:.1f}% of the dataset."
            )

        if profit_col:
            profit = pd.to_numeric(
                df[profit_col], errors="coerce"
            ).dropna()

            if not profit.empty and (profit < 0).any():
                risks.append(
                    "Negative profit values detected. "
                    "Investigate loss-making transactions."
                )

        if revenue_col:
            revenue = pd.to_numeric(
                df[revenue_col], errors="coerce"
            ).dropna()

            if not revenue.empty and (revenue < 0).any():
                risks.append(
                    "Negative revenue values detected. "
                    "Check refunds, returns, or incorrect entries."
                )

        if not risks:
            risks.append(
                "No major risks detected by the initial automated checks."
            )

        # ----------------------------------------------------
        # BUSINESS OPPORTUNITIES
        # ----------------------------------------------------

        opportunities = []

        if category_col and revenue_col:
            temp = df[[category_col, revenue_col]].copy()
            temp[revenue_col] = pd.to_numeric(
                temp[revenue_col], errors="coerce"
            )
            category_sales = (
                temp.groupby(category_col)[revenue_col]
                .sum()
                .dropna()
                .sort_values(ascending=False)
            )

            if len(category_sales) >= 2:
                opportunities.append(
                    f"Top-performing category: "
                    f"{category_sales.index[0]}."
                )

                opportunities.append(
                    f"Lowest-revenue category: "
                    f"{category_sales.index[-1]}. "
                    "Investigate whether it needs improvement."
                )

        if profit_col and revenue_col:
            revenue = pd.to_numeric(
                df[revenue_col], errors="coerce"
            ).sum()

            profit = pd.to_numeric(
                df[profit_col], errors="coerce"
            ).sum()

            if revenue > 0:
                margin = (profit / revenue) * 100

                opportunities.append(
                    f"Calculated overall profit margin: "
                    f"{margin:.2f}%. Review pricing and costs "
                    "to identify improvement opportunities."
                )

        if date_col:
            dates = pd.to_datetime(
                df[date_col], errors="coerce"
            ).dropna()

            if not dates.empty:
                opportunities.append(
                    "Date information is available. "
                    "Time-based sales and seasonal analysis "
                    "can be performed."
                )

        if not opportunities:
            opportunities.append(
                "Add revenue, profit, category, or date information "
                "to unlock more business opportunities."
            )

        # ----------------------------------------------------
        # STRATEGIC RECOMMENDATIONS
        # ----------------------------------------------------

        recommendations = []

        if df.isnull().sum().sum() > 0:
            recommendations.append(
                "Improve data quality by reviewing and handling "
                "missing values."
            )

        if df.duplicated().sum() > 0:
            recommendations.append(
                "Remove duplicate records before making "
                "business decisions."
            )

        if revenue_col:
            recommendations.append(
                "Monitor revenue regularly and compare performance "
                "across available business segments."
            )

        if profit_col:
            recommendations.append(
                "Track profit margins and investigate "
                "loss-making transactions."
            )

        if category_col:
            recommendations.append(
                "Compare category performance to identify "
                "areas for business improvement."
            )

        if not recommendations:
            recommendations.append(
                "Collect more business-related data to generate "
                "actionable recommendations."
            )

        # ----------------------------------------------------
        # RETURN RESULTS
        # ----------------------------------------------------

        return {
            "status": "success",
            "kpis": kpis,
            "risks": risks,
            "opportunities": opportunities,
            "recommendations": recommendations,
            "detected_columns": {
                "revenue": revenue_col,
                "profit": profit_col,
                "quantity": quantity_col,
                "date": date_col,
                "category": category_col
            }
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }
