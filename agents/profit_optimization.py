
import pandas as pd
import numpy as np


def run_profit_optimization(
    df,
    revenue_column=None,
    cost_column=None,
    product_column=None,
    quantity_column=None
):
    """
    Analyze business profitability and identify
    potential optimization opportunities.
    """

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    data = df.copy()

    # Detect columns automatically
    def detect_column(candidates):
        for candidate in candidates:
            for column in data.columns:
                if str(column).strip().lower() == candidate:
                    return column
        return None

    if revenue_column not in data.columns if revenue_column else True:
        revenue_column = detect_column([
            "revenue", "sales", "total_sales",
            "amount", "sales_amount", "total_revenue"
        ])

    if cost_column not in data.columns if cost_column else True:
        cost_column = detect_column([
            "cost", "total_cost", "expense",
            "expenses", "total_expense"
        ])

    if product_column not in data.columns if product_column else True:
        product_column = detect_column([
            "product", "product_name", "item",
            "category", "product_category"
        ])

    if quantity_column not in data.columns if quantity_column else True:
        quantity_column = detect_column([
            "quantity", "units_sold", "sales_quantity"
        ])

    if revenue_column is None:
        raise ValueError("Revenue column not found.")

    if cost_column is None:
        raise ValueError(
            "Cost column not found. Profit optimization "
            "requires a cost or expense column."
        )

    # Convert numeric values
    data[revenue_column] = pd.to_numeric(
        data[revenue_column], errors="coerce"
    )

    data[cost_column] = pd.to_numeric(
        data[cost_column], errors="coerce"
    )

    data = data.dropna(
        subset=[revenue_column, cost_column]
    )

    if data.empty:
        raise ValueError("No valid financial records found.")

    revenue = data[revenue_column]
    cost = data[cost_column]

    if (revenue < 0).any() or (cost < 0).any():
        raise ValueError(
            "Negative revenue or cost values need review "
            "before optimization."
        )

    data["Calculated_Profit"] = revenue - cost

    data["Profit_Margin_Percent"] = np.where(
        revenue != 0,
        (data["Calculated_Profit"] / revenue) * 100,
        np.nan
    )

    # Overall financial performance
    total_revenue = float(revenue.sum())
    total_cost = float(cost.sum())
    total_profit = total_revenue - total_cost

    profit_margin = (
        total_profit / total_revenue * 100
        if total_revenue != 0 else 0
    )

    average_revenue = float(revenue.mean())
    average_cost = float(cost.mean())

    # Product-wise profitability
    product_analysis = None

    if product_column:
        product_analysis = (
            data.groupby(product_column, dropna=False)
            .agg(
                Revenue=(revenue_column, "sum"),
                Cost=(cost_column, "sum"),
                Profit=("Calculated_Profit", "sum")
            )
            .reset_index()
        )

        product_analysis["Profit_Margin_Percent"] = np.where(
            product_analysis["Revenue"] != 0,
            (
                product_analysis["Profit"]
                / product_analysis["Revenue"]
            ) * 100,
            np.nan
        )

        product_analysis = product_analysis.sort_values(
            "Profit", ascending=False
        )

    # Quantity analysis
    quantity_analysis = None

    if quantity_column:
        data[quantity_column] = pd.to_numeric(
            data[quantity_column], errors="coerce"
        )

        quantity_analysis = data.groupby(
            product_column if product_column else revenue_column,
            dropna=False
        )[quantity_column].sum().reset_index()

    # Optimization recommendations
    recommendations = []

    if total_profit < 0:
        recommendations.append(
            "The business is operating at an overall loss. "
            "Review pricing, expenses and operating efficiency."
        )

    elif profit_margin < 10:
        recommendations.append(
            "Profit margin is below 10%. Review operating costs "
            "and evaluate pricing opportunities."
        )

    elif profit_margin < 20:
        recommendations.append(
            "Consider improving supplier pricing and reducing "
            "avoidable operational expenses."
        )

    else:
        recommendations.append(
            "Overall profitability is relatively strong. "
            "Focus on maintaining margins and sustainable growth."
        )

    if product_analysis is not None:
        loss_products = product_analysis[
            product_analysis["Profit"] < 0
        ]

        if not loss_products.empty:
            recommendations.append(
                f"{len(loss_products)} product/category entries "
                "are loss-making. Review their costs and pricing."
            )

        profitable_products = product_analysis[
            product_analysis["Profit"] > 0
        ]

        if not profitable_products.empty:
            best_product = profitable_products.iloc[0][product_column]

            recommendations.append(
                f"Highest-profit product/category: {best_product}. "
                "Investigate opportunities to expand its sales."
            )

    if average_cost > average_revenue:
        recommendations.append(
            "Average cost per record exceeds average revenue. "
            "Investigate expensive transactions."
        )

    # Scenario: potential cost reduction
    savings_5_percent = total_cost * 0.05
    projected_profit = total_profit + savings_5_percent

    optimization_summary = {
        "Total Revenue": round(total_revenue, 2),
        "Total Cost": round(total_cost, 2),
        "Total Profit": round(total_profit, 2),
        "Profit Margin (%)": round(profit_margin, 2),
        "Average Revenue": round(average_revenue, 2),
        "Average Cost": round(average_cost, 2),
        "Potential Savings at 5% Cost Reduction": round(
            savings_5_percent, 2
        ),
        "Illustrative Profit After 5% Cost Reduction": round(
            projected_profit, 2
        )
    }

    return {
        "summary": optimization_summary,
        "product_analysis": product_analysis,
        "quantity_analysis": quantity_analysis,
        "recommendations": recommendations,
        "detailed_data": data
    }
