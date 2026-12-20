
import pandas as pd
import numpy as np


def run_demand_sales_optimization(
    df,
    product_column=None,
    quantity_column=None,
    revenue_column=None,
    date_column=None,
    lead_time_days=7,
    review_period_days=7
):
    """
    Demand and Sales Optimization Agent.

    Analyzes product demand, sales trends,
    revenue performance and inventory requirements.
    """

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    if lead_time_days < 0 or review_period_days < 1:
        raise ValueError("Invalid inventory planning periods.")

    data = df.copy()

    # Automatic column detection
    def detect_column(candidates):
        for candidate in candidates:
            for column in data.columns:
                if str(column).strip().lower() == candidate:
                    return column
        return None

    if product_column not in data.columns if product_column else True:
        product_column = detect_column([
            "product", "product_name", "item",
            "category", "product_category"
        ])

    if quantity_column not in data.columns if quantity_column else True:
        quantity_column = detect_column([
            "quantity", "units_sold", "sales_quantity",
            "units", "demand"
        ])

    if revenue_column not in data.columns if revenue_column else True:
        revenue_column = detect_column([
            "revenue", "sales", "total_sales",
            "amount", "sales_amount", "total_revenue"
        ])

    if date_column not in data.columns if date_column else True:
        date_column = detect_column([
            "date", "order_date", "sales_date",
            "transaction_date"
        ])

    if product_column is None:
        raise ValueError("Product or category column not found.")

    if quantity_column is None:
        raise ValueError("Quantity or units sold column not found.")

    # Prepare data
    data[quantity_column] = pd.to_numeric(
        data[quantity_column], errors="coerce"
    )

    if revenue_column:
        data[revenue_column] = pd.to_numeric(
            data[revenue_column], errors="coerce"
        )

    data = data.dropna(
        subset=[product_column, quantity_column]
    ).copy()

    if data.empty:
        raise ValueError("No valid product sales records found.")

    if (data[quantity_column] < 0).any():
        raise ValueError(
            "Negative quantities detected. Review returns "
            "and adjustments before demand analysis."
        )

    # Product-wise sales analysis
    aggregation = {
        "Total_Units_Sold": (quantity_column, "sum"),
        "Number_of_Transactions": (quantity_column, "count"),
        "Average_Units_Per_Transaction": (
            quantity_column, "mean"
        )
    }

    if revenue_column:
        data = data.dropna(subset=[revenue_column])

        aggregation["Total_Revenue"] = (
            revenue_column, "sum"
        )

    product_analysis = (
        data.groupby(product_column, dropna=False)
        .agg(**aggregation)
        .reset_index()
    )

    # Sort by demand
    product_analysis = product_analysis.sort_values(
        "Total_Units_Sold",
        ascending=False
    ).reset_index(drop=True)

    # Demand classification
    total_units = product_analysis["Total_Units_Sold"].sum()

    if total_units > 0:
        product_analysis["Demand_Share_Percent"] = (
            product_analysis["Total_Units_Sold"]
            / total_units * 100
        )

        cumulative_share = (
            product_analysis["Demand_Share_Percent"].cumsum()
        )

        product_analysis["Demand_Category"] = np.select(
            [
                cumulative_share <= 80,
                cumulative_share <= 95
            ],
            [
                "High Demand",
                "Medium Demand"
            ],
            default="Low Demand"
        )
    else:
        product_analysis["Demand_Share_Percent"] = 0
        product_analysis["Demand_Category"] = "No Sales"

    # Revenue ranking
    if revenue_column:
        product_analysis = product_analysis.sort_values(
            "Total_Revenue",
            ascending=False
        ).reset_index(drop=True)

    # Inventory planning
    # Uses observed calendar span, not transaction count.
    inventory_analysis = None

    if date_column:
        data[date_column] = pd.to_datetime(
            data[date_column], errors="coerce"
        )

        valid_dates = data.dropna(subset=[date_column])

        if not valid_dates.empty:
            first_date = valid_dates[date_column].min()
            last_date = valid_dates[date_column].max()

            observed_days = (
                last_date.normalize() - first_date.normalize()
            ).days + 1

            inventory_analysis = product_analysis[
                [product_column, "Total_Units_Sold"]
            ].copy()

            inventory_analysis["Observed_Days"] = observed_days

            inventory_analysis["Average_Daily_Demand"] = (
                inventory_analysis["Total_Units_Sold"]
                / observed_days
            )

            inventory_analysis["Estimated_Lead_Time_Demand"] = (
                inventory_analysis["Average_Daily_Demand"]
                * lead_time_days
            )

            inventory_analysis["Suggested_Review_Stock"] = (
                inventory_analysis["Average_Daily_Demand"]
                * (lead_time_days + review_period_days)
            )

            inventory_analysis["Suggested_Review_Stock"] = (
                np.ceil(
                    inventory_analysis["Suggested_Review_Stock"]
                )
            ).astype(int)

            inventory_analysis["Planning_Note"] = np.where(
                inventory_analysis["Total_Units_Sold"] > 0,
                "Review against current stock",
                "No observed demand"
            )

    # Sales trend analysis
    sales_trend = None

    if date_column:
        trend_data = data.dropna(subset=[date_column]).copy()

        if not trend_data.empty:
            trend_data["Sales_Date"] = (
                trend_data[date_column].dt.to_period("M").dt.to_timestamp()
            )

            trend_aggregation = {
                "Units_Sold": (quantity_column, "sum")
            }

            if revenue_column:
                trend_aggregation["Revenue"] = (
                    revenue_column, "sum"
                )

            sales_trend = (
                trend_data.groupby("Sales_Date")
                .agg(**trend_aggregation)
                .reset_index()
            )

    # Best and lowest demand products
    best_selling = (
        product_analysis.iloc[0][product_column]
        if not product_analysis.empty
        and product_analysis["Total_Units_Sold"].max() > 0
        else None
    )

    positive_demand = product_analysis[
        product_analysis["Total_Units_Sold"] > 0
    ]

    low_demand = (
        positive_demand.iloc[-1][product_column]
        if not positive_demand.empty else None
    )

    # Business recommendations
    recommendations = []

    if best_selling is not None:
        recommendations.append(
            f"{best_selling} has the highest observed unit demand. "
            "Review its stock availability and replenishment needs."
        )

    if low_demand is not None:
        recommendations.append(
            f"{low_demand} has the lowest positive observed demand. "
            "Review its marketing, pricing and inventory levels."
        )

    if total_units == 0:
        recommendations.append(
            "No positive unit demand was recorded. "
            "Review the dataset before making inventory decisions."
        )

    if inventory_analysis is not None:
        recommendations.append(
            "Use the estimated daily demand and suggested review "
            "stock as planning estimates, then compare with actual "
            "inventory and supplier lead times."
        )
    else:
        recommendations.append(
            "Provide a valid date column to calculate "
            "calendar-based inventory planning estimates."
        )

    if revenue_column:
        best_revenue_product = product_analysis.iloc[0][product_column]

        recommendations.append(
            f"Compare revenue performance across products. "
            f"The highest-revenue product is {best_revenue_product}."
        )

    # Summary
    summary = {
        "Total Products": int(len(product_analysis)),
        "Total Units Sold": round(float(total_units), 2),
        "Best Selling Product": best_selling,
        "Lowest Positive Demand Product": low_demand
    }

    if revenue_column:
        summary["Total Revenue"] = round(
            float(product_analysis["Total_Revenue"].sum()), 2
        )

    if sales_trend is not None:
        summary["Number of Monthly Periods"] = len(sales_trend)

    return {
        "summary": summary,
        "product_analysis": product_analysis,
        "inventory_analysis": inventory_analysis,
        "sales_trend": sales_trend,
        "recommendations": recommendations
    }
