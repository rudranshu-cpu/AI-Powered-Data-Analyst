
# ==========================================================
# AI-POWERED DATA ANALYST
# STEP 16: CUSTOMER SEGMENTATION & RFM ANALYSIS
# ==========================================================

import pandas as pd
import numpy as np


# ==========================================================
# AUTOMATIC COLUMN DETECTION
# ==========================================================

def detect_customer_column(df):

    names = [
        "customer_id",
        "customerid",
        "customer",
        "client_id",
        "user_id"
    ]

    for col in df.columns:
        if str(col).strip().lower() in names:
            return col

    return None


def detect_transaction_date_column(df):

    names = [
        "order_date",
        "transaction_date",
        "purchase_date",
        "invoice_date",
        "date",
        "created_at"
    ]

    for col in df.columns:
        if str(col).strip().lower() in names:
            return col

    return None


def detect_monetary_column(df):

    names = [
        "revenue",
        "total_amount",
        "amount",
        "sales",
        "sales_amount",
        "monetary",
        "purchase_amount",
        "total_sales"
    ]

    for col in df.columns:
        if str(col).strip().lower() in names:
            return col

    return None


# ==========================================================
# PREPARE CUSTOMER TRANSACTIONS
# ==========================================================

def prepare_transactions(
    df,
    customer_column,
    date_column,
    monetary_column
):

    required = [
        customer_column,
        date_column,
        monetary_column
    ]

    if not all(col in df.columns for col in required):
        raise ValueError(
            "One or more selected columns do not exist."
        )

    data = df[required].copy()

    data.columns = [
        "CustomerID",
        "TransactionDate",
        "Monetary"
    ]

    data["TransactionDate"] = pd.to_datetime(
        data["TransactionDate"],
        errors="coerce"
    )

    data["Monetary"] = pd.to_numeric(
        data["Monetary"],
        errors="coerce"
    )

    data = data.dropna()

    data = data[
        data["CustomerID"].astype(str).str.strip() != ""
    ]

    if data.empty:
        raise ValueError(
            "No valid customer transactions found."
        )

    if (data["Monetary"] < 0).any():
        raise ValueError(
            "Negative transaction amounts found. "
            "Please resolve refunds or returns before RFM analysis."
        )

    return data


# ==========================================================
# CALCULATE RFM VALUES
# ==========================================================

def calculate_rfm(
    data,
    analysis_date=None
):

    if data is None or data.empty:
        raise ValueError("No transaction data available.")

    if analysis_date is None:

        analysis_date = (
            data["TransactionDate"].max()
            + pd.Timedelta(days=1)
        )

    analysis_date = pd.Timestamp(analysis_date)

    if analysis_date.tz is not None:
        analysis_date = analysis_date.tz_localize(None)

    if analysis_date <= data["TransactionDate"].max():
        raise ValueError(
            "Analysis date must be later than the latest transaction."
        )

    rfm = data.groupby("CustomerID").agg(

        Recency=(
            "TransactionDate",
            lambda x: (
                analysis_date - x.max()
            ).days
        ),

        Frequency=(
            "TransactionDate",
            "count"
        ),

        Monetary=(
            "Monetary",
            "sum"
        )

    ).reset_index()

    return rfm


# ==========================================================
# RFM SCORING
# ==========================================================

def calculate_rfm_scores(rfm):

    rfm = rfm.copy()

    # Rank-based scoring handles duplicate values
    # more safely than direct qcut.

    rfm["R_Score"] = (
        rfm["Recency"]
        .rank(method="average", ascending=False)
        .pipe(
            lambda x: np.ceil(
                x / len(x) * 5
            )
        )
        .clip(1, 5)
        .astype(int)
    )

    rfm["F_Score"] = (
        rfm["Frequency"]
        .rank(method="average", ascending=True)
        .pipe(
            lambda x: np.ceil(
                x / len(x) * 5
            )
        )
        .clip(1, 5)
        .astype(int)
    )

    rfm["M_Score"] = (
        rfm["Monetary"]
        .rank(method="average", ascending=True)
        .pipe(
            lambda x: np.ceil(
                x / len(x) * 5
            )
        )
        .clip(1, 5)
        .astype(int)
    )

    rfm["RFM_Score"] = (
        rfm["R_Score"].astype(str)
        + rfm["F_Score"].astype(str)
        + rfm["M_Score"].astype(str)
    )

    rfm["RFM_Total_Score"] = (
        rfm["R_Score"]
        + rfm["F_Score"]
        + rfm["M_Score"]
    )

    return rfm


# ==========================================================
# CUSTOMER SEGMENTATION
# ==========================================================

def assign_customer_segments(rfm):

    rfm = rfm.copy()

    def get_segment(row):

        r = row["R_Score"]
        f = row["F_Score"]
        m = row["M_Score"]

        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"

        elif r >= 3 and f >= 4:
            return "Loyal Customers"

        elif r >= 4 and f >= 2:
            return "Potential Loyalists"

        elif r >= 4 and f <= 2:
            return "Recent Customers"

        elif r <= 2 and f >= 3 and m >= 3:
            return "At Risk"

        elif r <= 2 and f <= 2:
            return "Lost Customers"

        elif m >= 4:
            return "Big Spenders"

        else:
            return "Regular Customers"

    rfm["Customer_Segment"] = rfm.apply(
        get_segment,
        axis=1
    )

    return rfm


# ==========================================================
# COMPLETE RFM ANALYSIS
# ==========================================================

def perform_rfm_analysis(
    df,
    customer_column=None,
    date_column=None,
    monetary_column=None,
    analysis_date=None
):

    if df is None or df.empty:
        raise ValueError("Please provide a valid dataset.")

    customer_column = (
        customer_column
        or detect_customer_column(df)
    )

    date_column = (
        date_column
        or detect_transaction_date_column(df)
    )

    monetary_column = (
        monetary_column
        or detect_monetary_column(df)
    )

    if not customer_column:
        raise ValueError(
            "Customer ID column not found. "
            "Please select a customer identifier."
        )

    if not date_column:
        raise ValueError(
            "Transaction date column not found."
        )

    if not monetary_column:
        raise ValueError(
            "Monetary or purchase amount column not found."
        )

    transactions = prepare_transactions(
        df,
        customer_column,
        date_column,
        monetary_column
    )

    rfm = calculate_rfm(
        transactions,
        analysis_date
    )

    rfm = calculate_rfm_scores(rfm)

    rfm = assign_customer_segments(rfm)

    # Segment summary.
    summary = (
        rfm.groupby("Customer_Segment")
        .agg(
            Customers=("CustomerID", "count"),
            Total_Revenue=("Monetary", "sum"),
            Average_Recency=("Recency", "mean"),
            Average_Frequency=("Frequency", "mean"),
            Average_Monetary=("Monetary", "mean")
        )
        .reset_index()
        .sort_values(
            "Total_Revenue",
            ascending=False
        )
    )

    total_customers = rfm["CustomerID"].nunique()

    total_revenue = rfm["Monetary"].sum()

    champions = (
        rfm["Customer_Segment"] == "Champions"
    ).sum()

    return {

        "rfm": rfm,

        "summary": summary,

        "transactions": transactions,

        "total_customers": int(total_customers),

        "total_revenue": round(
            float(total_revenue), 2
        ),

        "average_customer_value": round(
            float(rfm["Monetary"].mean()), 2
        ),

        "champions": int(champions),

        "customer_column": customer_column,

        "date_column": date_column,

        "monetary_column": monetary_column

    }
