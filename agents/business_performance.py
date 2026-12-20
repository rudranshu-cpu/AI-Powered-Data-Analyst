
# ============================================================
# BUSINESS PERFORMANCE ANALYSIS AGENT
# Step 18.2 - AI-Powered Data Analyst
# ============================================================

import pandas as pd
import numpy as np


def find_column(df, keywords):
    """Automatically detect relevant business columns."""

    for col in df.columns:
        name = str(col).lower().replace("_", " ").strip()

        if any(keyword in name for keyword in keywords):
            return col

    return None


def analyze_business_performance_details(df):

    if df is None or df.empty:
        return {
            "status": "error",
            "message": "Please upload a valid dataset."
        }

    try:
        results = {
            "status": "success",
            "summary": {},
            "revenue_analysis": {},
            "profit_analysis": {},
            "category_analysis": {},
            "monthly_analysis": {},
            "insights": []
        }

        # ----------------------------------------------------
        # DETECT BUSINESS COLUMNS
        # ----------------------------------------------------

        revenue_col = find_column(
            df, ["revenue", "sales", "amount", "total"]
        )

        profit_col = find_column(
            df, ["profit", "net income", "earnings"]
        )

        date_col = find_column(
            df, ["date", "order date", "transaction date"]
        )

        category_col = find_column(
            df, ["category", "product category", "segment"]
        )

        # ----------------------------------------------------
        # GENERAL DATA SUMMARY
        # ----------------------------------------------------

        results["summary"] = {
            "total_records": int(len(df)),
            "total_columns": int(len(df.columns)),
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_records": int(df.duplicated().sum())
        }

        # ----------------------------------------------------
        # REVENUE ANALYSIS
        # ----------------------------------------------------

        if revenue_col:

            revenue = pd.to_numeric(
                df[revenue_col], errors="coerce"
            ).dropna()

            if not revenue.empty:

                results["revenue_analysis"] = {
                    "column": str(revenue_col),
                    "total_revenue": round(float(revenue.sum()), 2),
                    "average_revenue": round(float(revenue.mean()), 2),
                    "maximum_revenue": round(float(revenue.max()), 2),
                    "minimum_revenue": round(float(revenue.min()), 2)
                }

                results["insights"].append(
                    f"Total recorded revenue is {revenue.sum():,.2f}."
                )

                if revenue.sum() > 0:
                    results["insights"].append(
                        f"Average revenue per record is "
                        f"{revenue.mean():,.2f}."
                    )

        # ----------------------------------------------------
        # PROFIT ANALYSIS
        # ----------------------------------------------------

        if profit_col:

            profit = pd.to_numeric(
                df[profit_col], errors="coerce"
            ).dropna()

            if not profit.empty:

                results["profit_analysis"] = {
                    "column": str(profit_col),
                    "total_profit": round(float(profit.sum()), 2),
                    "average_profit": round(float(profit.mean()), 2),
                    "maximum_profit": round(float(profit.max()), 2),
                    "minimum_profit": round(float(profit.min()), 2),
                    "loss_records": int((profit < 0).sum())
                }

                if (profit < 0).any():
                    results["insights"].append(
                        f"{int((profit < 0).sum())} records have "
                        "negative profit."
                    )

                if revenue_col:
                    revenue_values = pd.to_numeric(
                        df[revenue_col], errors="coerce"
                    )
                    combined = pd.DataFrame({
                        "revenue": revenue_values,
                        "profit": pd.to_numeric(
                            df[profit_col], errors="coerce"
                        )
                    }).dropna()

                    total_revenue = combined["revenue"].sum()
                    total_profit = combined["profit"].sum()

                    if total_revenue > 0:
                        margin = (
                            total_profit / total_revenue
                        ) * 100

                        results["profit_analysis"][
                            "profit_margin_percentage"
                        ] = round(float(margin), 2)

        # ----------------------------------------------------
        # CATEGORY-WISE ANALYSIS
        # ----------------------------------------------------

        if category_col and revenue_col:

            temp = df[[category_col, revenue_col]].copy()

            temp[revenue_col] = pd.to_numeric(
                temp[revenue_col], errors="coerce"
            )

            category_data = (
                temp.dropna(subset=[revenue_col])
                .groupby(category_col)[revenue_col]
                .sum()
                .sort_values(ascending=False)
            )

            if not category_data.empty:

                results["category_analysis"] = {
                    "revenue_by_category": {
                        str(k): round(float(v), 2)
                        for k, v in category_data.items()
                    },
                    "top_category": str(category_data.index[0]),
                    "lowest_category": str(category_data.index[-1])
                }

                results["insights"].append(
                    f"Top revenue-generating category: "
                    f"{category_data.index[0]}."
                )

        # ----------------------------------------------------
        # MONTHLY BUSINESS PERFORMANCE
        # ----------------------------------------------------

        if date_col and revenue_col:

            temp = df[[date_col, revenue_col]].copy()

            temp[date_col] = pd.to_datetime(
                temp[date_col], errors="coerce"
            )

            temp[revenue_col] = pd.to_numeric(
                temp[revenue_col], errors="coerce"
            )

            temp = temp.dropna()

            if not temp.empty:

                temp["Month"] = (
                    temp[date_col].dt.to_period("M").astype(str)
                )

                monthly = (
                    temp.groupby("Month")[revenue_col]
                    .sum()
                    .sort_index()
                )

                monthly_data = {
                    str(k): round(float(v), 2)
                    for k, v in monthly.items()
                }

                results["monthly_analysis"] = {
                    "monthly_revenue": monthly_data
                }

                if len(monthly) >= 2:

                    first_value = float(monthly.iloc[0])
                    latest_value = float(monthly.iloc[-1])

                    if first_value != 0:

                        growth = (
                            (latest_value - first_value)
                            / abs(first_value)
                        ) * 100

                        results["monthly_analysis"][
                            "first_to_last_change_percentage"
                        ] = round(float(growth), 2)

                        results["insights"].append(
                            f"Revenue changed by {growth:.2f}% "
                            "between the first and last available months."
                        )

        # ----------------------------------------------------
        # FINAL STATUS
        # ----------------------------------------------------

        if not results["insights"]:
            results["insights"].append(
                "No detailed business insights could be generated. "
                "Consider adding revenue, profit, category, or date columns."
            )

        results["detected_columns"] = {
            "revenue": revenue_col,
            "profit": profit_col,
            "date": date_col,
            "category": category_col
        }

        return results

    except Exception as e:

        return {
            "status": "error",
            "message": str(e)
        }
