
# ==========================================================
# AI-POWERED DATA ANALYST
# STEP 15: ADVANCED TIME-SERIES FORECASTING
# ==========================================================

import numpy as np
import pandas as pd


# ==========================================================
# COLUMN DETECTION
# ==========================================================

def detect_date_column(df):

    date_names = [
        "date", "order_date", "sales_date",
        "transaction_date", "invoice_date",
        "created_at", "datetime", "timestamp"
    ]

    for col in df.columns:
        if str(col).strip().lower() in date_names:
            return col

    for col in df.columns:
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().mean() >= 0.70:
            return col

    return None


def detect_sales_column(df):

    names = [
        "quantity", "units_sold", "sales_quantity",
        "units", "items_sold", "total_units",
        "sales_volume", "number_of_sales"
    ]

    for col in df.columns:
        if str(col).strip().lower() in names:
            return col

    return None


def detect_revenue_column(df):

    names = [
        "revenue", "total_revenue", "sales_amount",
        "total_sales", "amount", "net_sales",
        "total_amount", "profit"
    ]

    for col in df.columns:
        if str(col).strip().lower() in names:
            return col

    return None


# ==========================================================
# MONTHLY DATA PREPARATION
# ==========================================================

def prepare_monthly_data(
    df,
    date_column,
    metric_column
):

    if date_column not in df.columns:
        raise ValueError("Selected date column does not exist.")

    if metric_column not in df.columns:
        raise ValueError("Selected metric column does not exist.")

    data = df[[date_column, metric_column]].copy()

    data[date_column] = pd.to_datetime(
        data[date_column],
        errors="coerce"
    )

    data[metric_column] = pd.to_numeric(
        data[metric_column],
        errors="coerce"
    )

    data = data.dropna()

    if data.empty:
        raise ValueError("No valid date and numeric values found.")

    # Aggregate data monthly.
    data["Month"] = (
        data[date_column]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    monthly = (
        data.groupby("Month")[metric_column]
        .sum()
        .sort_index()
    )

    # Include missing months.
    full_index = pd.date_range(
        start=monthly.index.min(),
        end=monthly.index.max(),
        freq="MS"
    )

    monthly = monthly.reindex(full_index)

    # Missing months are treated as zero activity.
    monthly = monthly.fillna(0)

    monthly.index.name = "Date"

    return monthly


# ==========================================================
# FORECASTING MODEL
# Trend regression + optional monthly seasonality
# ==========================================================

def fit_forecast_model(values, periods=6):

    values = np.asarray(values, dtype=float)

    if len(values) < 6:
        raise ValueError(
            "At least 6 months of historical data are required."
        )

    if not np.isfinite(values).all():
        raise ValueError("Data contains invalid numeric values.")

    n = len(values)

    time = np.arange(n, dtype=float)

    # Linear trend.
    slope, intercept = np.polyfit(time, values, 1)

    fitted = intercept + slope * time

    # Seasonal adjustment requires at least 24 months.
    seasonal_effects = np.zeros(12)

    if n >= 24:

        residuals = values - fitted

        month_numbers = np.arange(n) % 12

        for month in range(12):

            month_residuals = residuals[
                month_numbers == month
            ]

            if len(month_residuals) > 0:
                seasonal_effects[month] = np.mean(
                    month_residuals
                )

        # Center seasonal effects.
        seasonal_effects -= np.mean(seasonal_effects)

    # Forecast future periods.
    future_time = np.arange(n, n + periods)

    future_trend = intercept + slope * future_time

    future_months = future_time % 12

    future_values = (
        future_trend + seasonal_effects[future_months]
    )

    # Prevent negative forecasts for non-negative metrics.
    if np.all(values >= 0):
        future_values = np.maximum(future_values, 0)

    fitted_values = (
        fitted + seasonal_effects[np.arange(n) % 12]
    )

    return fitted_values, future_values


# ==========================================================
# MODEL EVALUATION
# ==========================================================

def evaluate_forecast(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))

    rmse = np.sqrt(np.mean(errors ** 2))

    nonzero = actual != 0

    if np.any(nonzero):

        mape = np.mean(
            np.abs(
                errors[nonzero] / actual[nonzero]
            )
        ) * 100

    else:
        mape = None

    return {
        "MAE": round(float(mae), 3),
        "RMSE": round(float(rmse), 3),
        "MAPE": (
            round(float(mape), 2)
            if mape is not None
            else None
        )
    }


# ==========================================================
# SINGLE METRIC FORECASTING
# ==========================================================

def forecast_metric(
    df,
    date_column,
    metric_column,
    metric_name,
    periods=6
):

    if periods < 1:
        raise ValueError("Forecast periods must be positive.")

    monthly = prepare_monthly_data(
        df,
        date_column,
        metric_column
    )

    if len(monthly) < 6:
        raise ValueError(
            f"{metric_name} needs at least 6 months of history."
        )

    values = monthly.values

    # Hold out the latest historical periods for evaluation.
    test_size = min(
        6,
        max(2, int(round(len(values) * 0.20)))
    )

    if len(values) - test_size < 6:
        test_size = len(values) - 6

    train = values[:-test_size]
    test = values[-test_size:]

    # Backtesting.
    _, test_predictions = fit_forecast_model(
        train,
        periods=test_size
    )

    evaluation = evaluate_forecast(
        test,
        test_predictions
    )

    # Fit on all available history.
    fitted, predictions = fit_forecast_model(
        values,
        periods=periods
    )

    future_dates = pd.date_range(
        start=monthly.index[-1] + pd.offsets.MonthBegin(1),
        periods=periods,
        freq="MS"
    )

    historical_df = pd.DataFrame({
        "Date": monthly.index,
        "Actual": values,
        "Fitted": fitted
    })

    # Approximate uncertainty using historical residual spread.
    residual_std = float(np.std(values - fitted))

    margin = 1.96 * residual_std

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Metric": metric_name,
        "Forecast": predictions,
        "Lower_Bound": np.maximum(
            predictions - margin, 0
        ) if np.all(values >= 0) else predictions - margin,
        "Upper_Bound": predictions + margin
    })

    return {
        "historical": historical_df,
        "forecast": forecast_df,
        "metrics": evaluation,
        "total_historical": round(float(np.sum(values)), 2),
        "average_monthly": round(float(np.mean(values)), 2),
        "next_period_forecast": round(float(predictions[0]), 2),
        "forecast_total": round(float(np.sum(predictions)), 2),
        "model": "Linear Trend with Optional Monthly Seasonality"
    }


# ==========================================================
# COMPLETE SALES AND REVENUE FORECASTING
# ==========================================================

def forecast_time_series(
    df,
    date_column=None,
    sales_column=None,
    revenue_column=None,
    periods=6
):

    if df is None or df.empty:
        raise ValueError("Please provide a valid dataset.")

    if periods < 1:
        raise ValueError("Forecast periods must be positive.")

    date_column = (
        date_column or detect_date_column(df)
    )

    sales_column = (
        sales_column or detect_sales_column(df)
    )

    revenue_column = (
        revenue_column or detect_revenue_column(df)
    )

    if date_column is None:
        raise ValueError(
            "No date column detected. Please select a date column."
        )

    results = {}

    errors = {}

    # Sales forecasting.
    if sales_column:

        try:
            results["Sales"] = forecast_metric(
                df,
                date_column,
                sales_column,
                "Sales",
                periods
            )

        except Exception as e:
            errors["Sales"] = str(e)

    else:
        errors["Sales"] = (
            "Sales column not detected. "
            "Select a quantity or units-sold column."
        )

    # Revenue forecasting.
    if revenue_column:

        try:
            results["Revenue"] = forecast_metric(
                df,
                date_column,
                revenue_column,
                "Revenue",
                periods
            )

        except Exception as e:
            errors["Revenue"] = str(e)

    else:
        errors["Revenue"] = (
            "Revenue column not detected. "
            "Select a revenue or sales-amount column."
        )

    if not results:
        raise ValueError(
            "Neither Sales nor Revenue could be forecast. "
            + str(errors)
        )

    return {
        "results": results,
        "errors": errors,
        "date_column": date_column,
        "sales_column": sales_column,
        "revenue_column": revenue_column,
        "frequency": "Monthly",
        "periods": periods
    }
