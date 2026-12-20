
import pandas as pd
import numpy as np


def run_what_if_analysis(
    df,
    revenue_column=None,
    cost_column=None,
    price_change_pct=0,
    quantity_change_pct=0,
    cost_change_pct=0
):
    """
    Perform What-If Scenario Analysis.

    All percentage inputs represent percentage changes.
    """

    if df is None or df.empty:
        raise ValueError("Please provide a non-empty dataset.")

    data = df.copy()

    def find_column(columns):
        for column in columns:
            for existing in data.columns:
                if str(existing).strip().lower() == column.lower():
                    return existing
        return None

    # Detect revenue column
    if revenue_column not in data.columns if revenue_column else True:
        revenue_column = find_column([
            "revenue", "sales", "total_sales",
            "sales_amount", "amount", "total_revenue"
        ])

    # Detect cost column
    if cost_column not in data.columns if cost_column else True:
        cost_column = find_column([
            "cost", "total_cost", "expense",
            "expenses", "total_expense"
        ])

    # Detect price and quantity columns
    price_col = find_column([
        "price", "unit_price", "selling_price"
    ])

    quantity_col = find_column([
        "quantity", "units_sold", "sales_quantity"
    ])

    # Calculate baseline revenue
    if revenue_column:
        revenue = pd.to_numeric(
            data[revenue_column], errors="coerce"
        ).fillna(0).sum()

    elif price_col and quantity_col:
        revenue = (
            pd.to_numeric(data[price_col], errors="coerce").fillna(0)
            * pd.to_numeric(data[quantity_col], errors="coerce").fillna(0)
        ).sum()

    else:
        raise ValueError(
            "Revenue data not found. Provide a revenue column "
            "or both price and quantity columns."
        )

    # Calculate baseline cost
    has_cost = cost_column is not None

    if has_cost:
        cost = pd.to_numeric(
            data[cost_column], errors="coerce"
        ).fillna(0).sum()
    else:
        cost = None

    # Calculate scenario
    new_revenue = (
        revenue
        * (1 + price_change_pct / 100)
        * (1 + quantity_change_pct / 100)
    )

    new_cost = (
        cost * (1 + cost_change_pct / 100)
        if has_cost else None
    )

    baseline_profit = revenue - cost if has_cost else None
    scenario_profit = (
        new_revenue - new_cost if has_cost else None
    )

    revenue_change = new_revenue - revenue

    profit_change = (
        scenario_profit - baseline_profit
        if has_cost else None
    )

    results = pd.DataFrame([
        {
            "Metric": "Revenue",
            "Current": revenue,
            "Scenario": new_revenue,
            "Difference": revenue_change
        }
    ])

    if has_cost:
        results = pd.concat([
            results,
            pd.DataFrame([
                {
                    "Metric": "Cost",
                    "Current": cost,
                    "Scenario": new_cost,
                    "Difference": new_cost - cost
                },
                {
                    "Metric": "Profit",
                    "Current": baseline_profit,
                    "Scenario": scenario_profit,
                    "Difference": profit_change
                }
            ])
        ], ignore_index=True)

    return {
        "results": results,
        "current_revenue": revenue,
        "scenario_revenue": new_revenue,
        "revenue_change": revenue_change,
        "current_cost": cost,
        "scenario_cost": new_cost,
        "current_profit": baseline_profit,
        "scenario_profit": scenario_profit,
        "profit_change": profit_change,
        "has_cost_data": has_cost
    }
