import pandas as pd


def generate_executive_kpis(
    df,
    revenue_column=None,
    cost_column=None,
    product_column=None,
    quantity_column=None
):
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    def detect_column(supplied, candidates):
        if supplied:
            if supplied not in df.columns:
                raise ValueError(f"Column not found: {supplied}")
            return supplied

        lookup = {
            str(col).strip().lower(): col
            for col in df.columns
        }

        return next(
            (lookup[c] for c in candidates if c in lookup),
            None
        )

    revenue_column = detect_column(
        revenue_column,
        ["revenue", "sales", "total_sales",
         "sales_amount", "amount"]
    )

    cost_column = detect_column(
        cost_column,
        ["cost", "total_cost", "expense",
         "expenses", "total_expense"]
    )

    product_column = detect_column(
        product_column,
        ["product", "product_name", "item"]
    )

    quantity_column = detect_column(
        quantity_column,
        ["quantity", "units_sold", "qty"]
    )

    if revenue_column is None:
        raise ValueError("Revenue column not found.")

    revenue = pd.to_numeric(
        df[revenue_column], errors="coerce"
    ).fillna(0)

    total_revenue = float(revenue.sum())

    total_cost = None
    total_profit = None
    profit_margin = None

    if cost_column:
        cost = pd.to_numeric(
            df[cost_column], errors="coerce"
        ).fillna(0)

        total_cost = float(cost.sum())
        total_profit = total_revenue - total_cost

        if total_revenue != 0:
            profit_margin = (
                total_profit / total_revenue
            ) * 100

    total_quantity = None

    if quantity_column:
        quantity = pd.to_numeric(
            df[quantity_column], errors="coerce"
        ).fillna(0)

        total_quantity = float(quantity.sum())

    total_products = (
        int(df[product_column].nunique())
        if product_column else None
    )

    return {
        "total_revenue": total_revenue,
        "total_cost": total_cost,
        "total_profit": total_profit,
        "profit_margin": profit_margin,
        "total_quantity": total_quantity,
        "total_products": total_products,
        "total_records": int(len(df)),
        "average_revenue": float(revenue.mean()),
        "highest_revenue": float(revenue.max()),
        "lowest_revenue": float(revenue.min())
    }