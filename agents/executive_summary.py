
import pandas as pd


def generate_executive_summary(df):
    if df is None or df.empty:
        return "No data available to generate an executive summary."

    data = df.copy()

    def find_column(candidates):
        lookup = {
            str(col).strip().lower(): col
            for col in data.columns
        }

        for candidate in candidates:
            if candidate in lookup:
                return lookup[candidate]

        return None

    revenue_col = find_column([
        "revenue", "sales", "total_sales",
        "sales_amount", "amount"
    ])

    cost_col = find_column([
        "cost", "total_cost", "expense",
        "expenses", "total_expense"
    ])

    product_col = find_column([
        "product", "product_name", "item"
    ])

    quantity_col = find_column([
        "quantity", "units_sold", "qty"
    ])

    date_col = find_column([
        "date", "order_date", "sales_date",
        "transaction_date"
    ])

    lines = [
        "EXECUTIVE BUSINESS SUMMARY",
        "=" * 40,
        "",
        "1. DATASET OVERVIEW",
        f"Total records analysed: {len(data)}",
        f"Total columns: {len(data.columns)}",
        ""
    ]

    if revenue_col:
        revenue = pd.to_numeric(
            data[revenue_col], errors="coerce"
        ).dropna()

        if not revenue.empty:
            total_revenue = revenue.sum()

            lines.extend([
                "2. REVENUE PERFORMANCE",
                f"Total revenue: {total_revenue:,.2f}",
                f"Average revenue per record: {revenue.mean():,.2f}",
                f"Highest recorded revenue: {revenue.max():,.2f}",
                f"Lowest recorded revenue: {revenue.min():,.2f}",
                ""
            ])

    if cost_col:
        cost = pd.to_numeric(
            data[cost_col], errors="coerce"
        ).dropna()

        if revenue_col:
            revenue_all = pd.to_numeric(
                data[revenue_col], errors="coerce"
            ).fillna(0)

            cost_all = pd.to_numeric(
                data[cost_col], errors="coerce"
            ).fillna(0)

            total_revenue = revenue_all.sum()
            total_cost = cost_all.sum()
            profit = total_revenue - total_cost

            margin = (
                profit / total_revenue * 100
                if total_revenue != 0 else 0
            )

            lines.extend([
                "3. PROFITABILITY",
                f"Total cost: {total_cost:,.2f}",
                f"Estimated profit: {profit:,.2f}",
                f"Profit margin: {margin:.2f}%",
                ""
            ])

    if product_col and revenue_col:
        product_sales = data.copy()

        product_sales["_revenue"] = pd.to_numeric(
            product_sales[revenue_col],
            errors="coerce"
        )

        top_products = (
            product_sales.groupby(product_col)["_revenue"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
        )

        lines.extend([
            "4. TOP-PERFORMING PRODUCTS"
        ])

        for product, value in top_products.items():
            lines.append(
                f"{product}: {value:,.2f}"
            )

        lines.append("")

    if quantity_col:
        quantity = pd.to_numeric(
            data[quantity_col], errors="coerce"
        ).fillna(0)

        lines.extend([
            "5. SALES VOLUME",
            f"Total quantity sold: {quantity.sum():,.0f}",
            ""
        ])

    if date_col and revenue_col:
        dated = data[[date_col, revenue_col]].copy()

        dated["_date"] = pd.to_datetime(
            dated[date_col], errors="coerce"
        )

        dated["_revenue"] = pd.to_numeric(
            dated[revenue_col], errors="coerce"
        )

        dated = dated.dropna(
            subset=["_date", "_revenue"]
        )

        if not dated.empty:
            monthly = (
                dated.groupby(
                    dated["_date"].dt.to_period("M")
                )["_revenue"].sum()
            )

            lines.extend([
                "6. TIME-PERIOD PERFORMANCE",
                f"Months covered: {len(monthly)}",
                f"Best revenue month: {monthly.idxmax()}",
                f"Lowest revenue month: {monthly.idxmin()}",
                ""
            ])

    lines.extend([
        "7. MANAGEMENT OBSERVATIONS",
        "- Review revenue and profitability trends regularly.",
        "- Identify high-performing products.",
        "- Monitor costs and sales volume.",
        "- Use forecasting to support future business planning.",
        "",
        "Note: Findings are based on the uploaded dataset."
    ])

    return "\n".join(lines)
