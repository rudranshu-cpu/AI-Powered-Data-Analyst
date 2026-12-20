
import pandas as pd
import plotly.express as px


def detect_column(df, candidates):
    lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]

    return None


def prepare_business_data(df):
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    data = df.copy()

    revenue_col = detect_column(
        data,
        ["revenue", "sales", "total_sales",
         "sales_amount", "amount"]
    )

    cost_col = detect_column(
        data,
        ["cost", "total_cost", "expense",
         "expenses", "total_expense"]
    )

    product_col = detect_column(
        data,
        ["product", "product_name", "item"]
    )

    date_col = detect_column(
        data,
        ["date", "order_date", "sales_date",
         "transaction_date"]
    )

    quantity_col = detect_column(
        data,
        ["quantity", "units_sold", "qty"]
    )

    if revenue_col:
        data["_revenue"] = pd.to_numeric(
            data[revenue_col], errors="coerce"
        )

    if cost_col:
        data["_cost"] = pd.to_numeric(
            data[cost_col], errors="coerce"
        )

    if date_col:
        data["_date"] = pd.to_datetime(
            data[date_col], errors="coerce"
        )

    if quantity_col:
        data["_quantity"] = pd.to_numeric(
            data[quantity_col], errors="coerce"
        )

    if "_revenue" in data.columns and "_cost" in data.columns:
        data["_profit"] = data["_revenue"] - data["_cost"]

    return data, {
        "revenue": revenue_col,
        "cost": cost_col,
        "product": product_col,
        "date": date_col,
        "quantity": quantity_col
    }


def generate_revenue_chart(data):
    if "_revenue" not in data.columns:
        return None

    chart_data = data.dropna(subset=["_revenue"])

    return px.histogram(
        chart_data,
        x="_revenue",
        nbins=20,
        title="Revenue Distribution",
        labels={"_revenue": "Revenue"}
    )


def generate_profit_cost_chart(data):
    if "_profit" not in data.columns:
        return None

    totals = pd.DataFrame({
        "Metric": ["Revenue", "Cost", "Profit"],
        "Amount": [
            data["_revenue"].sum(),
            data["_cost"].sum(),
            data["_profit"].sum()
        ]
    })

    return px.bar(
        totals,
        x="Metric",
        y="Amount",
        title="Revenue vs Cost vs Profit",
        text_auto=True
    )


def generate_product_sales_chart(data, product_col):
    if not product_col or "_revenue" not in data.columns:
        return None

    grouped = (
        data.groupby(product_col, dropna=False)["_revenue"]
        .sum()
        .reset_index()
        .sort_values("_revenue", ascending=False)
        .head(10)
    )

    return px.bar(
        grouped,
        x=product_col,
        y="_revenue",
        title="Top 10 Products by Revenue",
        text_auto=True
    )


def generate_monthly_sales_chart(data):
    if "_date" not in data.columns or "_revenue" not in data.columns:
        return None

    monthly = data.dropna(subset=["_date", "_revenue"]).copy()

    monthly["Month"] = monthly["_date"].dt.to_period(
        "M"
    ).astype(str)

    monthly = (
        monthly.groupby("Month")["_revenue"]
        .sum()
        .reset_index()
    )

    return px.line(
        monthly,
        x="Month",
        y="_revenue",
        markers=True,
        title="Monthly Revenue Trend"
    )


def generate_quantity_chart(data, product_col):
    if (
        not product_col
        or "_quantity" not in data.columns
    ):
        return None

    grouped = (
        data.groupby(product_col, dropna=False)["_quantity"]
        .sum()
        .reset_index()
        .sort_values("_quantity", ascending=False)
        .head(10)
    )

    return px.bar(
        grouped,
        x=product_col,
        y="_quantity",
        title="Top 10 Products by Quantity Sold"
    )


def generate_all_business_charts(df):
    data, columns = prepare_business_data(df)

    return {
        "revenue_distribution": generate_revenue_chart(data),
        "profit_cost": generate_profit_cost_chart(data),
        "product_sales": generate_product_sales_chart(
            data, columns["product"]
        ),
        "monthly_sales": generate_monthly_sales_chart(data),
        "quantity_sales": generate_quantity_chart(
            data, columns["product"]
        )
    }
