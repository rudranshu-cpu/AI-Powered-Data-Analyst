
# ============================================================
# BUSINESS RISK & OPPORTUNITY DETECTION
# Step 18.3 - AI-Powered Data Analyst
# ============================================================

import pandas as pd
import numpy as np


def find_column(df, keywords):

    for col in df.columns:
        name = str(col).lower().replace("_", " ").strip()

        if any(keyword in name for keyword in keywords):
            return col

    return None


def detect_business_risks_and_opportunities(df):

    if df is None or df.empty:
        return {
            "status": "error",
            "message": "Please upload a valid dataset."
        }

    try:
        risks = []
        opportunities = []

        risk_details = []
        opportunity_details = []

        # ----------------------------------------------------
        # DETECT BUSINESS COLUMNS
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
            df, ["category", "product category", "segment"]
        )

        # ----------------------------------------------------
        # DATA QUALITY RISKS
        # ----------------------------------------------------

        total_cells = df.shape[0] * df.shape[1]

        missing_percentage = (
            df.isnull().sum().sum() / total_cells
        ) * 100

        if missing_percentage > 10:

            risks.append("High Missing Data Risk")

            risk_details.append({
                "risk": "Missing Values",
                "severity": "High",
                "description": (
                    f"{missing_percentage:.2f}% of dataset values "
                    "are missing."
                ),
                "action": "Review and handle missing values."
            })

        elif missing_percentage > 0:

            risks.append("Missing Data Detected")

            risk_details.append({
                "risk": "Missing Values",
                "severity": "Medium",
                "description": (
                    f"{missing_percentage:.2f}% of values are missing."
                ),
                "action": "Review incomplete records."
            })

        duplicate_count = int(df.duplicated().sum())

        if duplicate_count > 0:

            risks.append("Duplicate Records Detected")

            risk_details.append({
                "risk": "Duplicate Records",
                "severity": "Medium",
                "description": (
                    f"{duplicate_count} duplicate records detected."
                ),
                "action": "Check and remove duplicate records."
            })

        # ----------------------------------------------------
        # REVENUE RISKS
        # ----------------------------------------------------

        if revenue_col:

            revenue = pd.to_numeric(
                df[revenue_col], errors="coerce"
            ).dropna()

            if not revenue.empty:

                negative_revenue = int((revenue < 0).sum())

                if negative_revenue > 0:

                    risks.append("Negative Revenue Detected")

                    risk_details.append({
                        "risk": "Negative Revenue",
                        "severity": "High",
                        "description": (
                            f"{negative_revenue} negative revenue "
                            "records detected."
                        ),
                        "action": (
                            "Investigate refunds, returns, "
                            "or incorrect transactions."
                        )
                    })

                if len(revenue) >= 2 and revenue.sum() > 0:

                    if revenue.std() > 0:
                        coefficient = (
                            revenue.std() / abs(revenue.mean())
                            if revenue.mean() != 0 else 0
                        )

                        if coefficient > 1:

                            risks.append("High Revenue Variability")

                            risk_details.append({
                                "risk": "Revenue Variability",
                                "severity": "Medium",
                                "description": (
                                    "Revenue values vary significantly "
                                    "across records."
                                ),
                                "action": (
                                    "Investigate unusual transactions "
                                    "and revenue concentration."
                                )
                            })

                # Top category opportunity

                if category_col:

                    temp = pd.DataFrame({
                        "category": df[category_col],
                        "revenue": pd.to_numeric(
                            df[revenue_col], errors="coerce"
                        )
                    }).dropna()

                    if not temp.empty:

                        category_sales = (
                            temp.groupby("category")["revenue"]
                            .sum()
                            .sort_values(ascending=False)
                        )

                        if len(category_sales) >= 2:

                            top_category = category_sales.index[0]
                            top_revenue = category_sales.iloc[0]

                            opportunities.append(
                                "Top Performing Category"
                            )

                            opportunity_details.append({
                                "opportunity": "Top Category",
                                "description": (
                                    f"{top_category} generates the "
                                    f"highest recorded revenue: "
                                    f"{top_revenue:,.2f}."
                                ),
                                "action": (
                                    "Study its performance and "
                                    "identify opportunities to scale."
                                )
                            })

                            lowest_category = category_sales.index[-1]

                            opportunities.append(
                                "Underperforming Category Review"
                            )

                            opportunity_details.append({
                                "opportunity": "Category Improvement",
                                "description": (
                                    f"{lowest_category} has the "
                                    "lowest recorded category revenue."
                                ),
                                "action": (
                                    "Investigate demand, pricing, "
                                    "marketing, and product performance."
                                )
                            })

        # ----------------------------------------------------
        # PROFIT RISKS
        # ----------------------------------------------------

        if profit_col:

            profit = pd.to_numeric(
                df[profit_col], errors="coerce"
            ).dropna()

            if not profit.empty:

                loss_count = int((profit < 0).sum())

                if loss_count > 0:

                    risks.append("Loss-Making Transactions")

                    risk_details.append({
                        "risk": "Negative Profit",
                        "severity": "High",
                        "description": (
                            f"{loss_count} records contain negative profit."
                        ),
                        "action": (
                            "Investigate costs, pricing, discounts, "
                            "and returns."
                        )
                    })

                if profit.mean() > 0:

                    opportunities.append("Profit Improvement")

                    opportunity_details.append({
                        "opportunity": "Profit Optimization",
                        "description": (
                            "Positive average profit is present "
                            "in the available records."
                        ),
                        "action": (
                            "Evaluate ways to improve margins "
                            "while maintaining sales."
                        )
                    })

        # ----------------------------------------------------
        # DATE-BASED OPPORTUNITIES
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
                    temp.groupby("Month")[revenue_col].sum()
                    .sort_index()
                )

                if len(monthly) >= 2:

                    latest = float(monthly.iloc[-1])
                    previous = float(monthly.iloc[-2])

                    if previous != 0:

                        change = (
                            (latest - previous) / abs(previous)
                        ) * 100

                        if change > 0:

                            opportunities.append(
                                "Recent Revenue Growth"
                            )

                            opportunity_details.append({
                                "opportunity": "Revenue Growth",
                                "description": (
                                    f"Revenue increased by "
                                    f"{change:.2f}% between the "
                                    "last two available months."
                                ),
                                "action": (
                                    "Investigate what drove the increase "
                                    "and assess whether it can be sustained."
                                )
                            })

                        elif change < 0:

                            risks.append("Recent Revenue Decline")

                            risk_details.append({
                                "risk": "Revenue Decline",
                                "severity": "Medium",
                                "description": (
                                    f"Revenue decreased by "
                                    f"{abs(change):.2f}% between the "
                                    "last two available months."
                                ),
                                "action": (
                                    "Investigate demand, seasonality, "
                                    "pricing, and customer activity."
                                )
                            })

        # ----------------------------------------------------
        # FALLBACK MESSAGES
        # ----------------------------------------------------

        if not risks:

            risks.append("No Major Risks Detected")

        if not opportunities:

            opportunities.append(
                "More Business Data Required"
            )

            opportunity_details.append({
                "opportunity": "Data Expansion",
                "description": (
                    "Additional business columns could reveal "
                    "more opportunities."
                ),
                "action": (
                    "Consider collecting revenue, profit, date, "
                    "and category information."
                )
            })

        # ----------------------------------------------------
        # RETURN RESULTS
        # ----------------------------------------------------

        return {
            "status": "success",
            "risk_count": len(risk_details),
            "opportunity_count": len(opportunity_details),
            "risks": risks,
            "risk_details": risk_details,
            "opportunities": opportunities,
            "opportunity_details": opportunity_details,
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
