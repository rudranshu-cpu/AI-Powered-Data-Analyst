
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


def business_revenue_forecast(
    df,
    date_column,
    revenue_column,
    periods=30,
    frequency="D",
    model_type="linear"
):
    """
    Business Revenue Forecasting Agent.

    Parameters:
        df: Historical business dataset
        date_column: Date column name
        revenue_column: Revenue or sales column name
        periods: Number of future periods
        frequency: D (daily), W (weekly), MS (monthly)
        model_type: linear or random_forest

    Returns:
        Dictionary containing historical data,
        forecast, metrics and business insights.
    """

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    if date_column not in df.columns:
        raise ValueError("Selected date column does not exist.")

    if revenue_column not in df.columns:
        raise ValueError("Selected revenue column does not exist.")

    if not isinstance(periods, int) or not 1 <= periods <= 365:
        raise ValueError("Forecast periods must be between 1 and 365.")

    if frequency not in ["D", "W", "MS"]:
        raise ValueError("Frequency must be D, W or MS.")

    # Prepare historical data
    data = df[[date_column, revenue_column]].copy()

    data[date_column] = pd.to_datetime(
        data[date_column], errors="coerce"
    )

    data[revenue_column] = pd.to_numeric(
        data[revenue_column], errors="coerce"
    )

    data = data.dropna()

    if len(data) < 5:
        raise ValueError(
            "At least 5 valid historical records are required."
        )

    if (data[revenue_column] < 0).any():
        raise ValueError(
            "Negative revenue values are not supported by this agent."
        )

    # Aggregate revenue by selected frequency
    historical = (
        data.set_index(date_column)[revenue_column]
        .resample(frequency)
        .sum()
        .fillna(0)
        .reset_index()
    )

    historical.columns = ["Date", "Revenue"]

    if len(historical) < 5:
        raise ValueError(
            "Not enough time periods after date aggregation. "
            "Try a smaller aggregation interval."
        )

    # Create time-based features
    def create_features(series):
        features = pd.DataFrame(index=series.index)

        features["Time"] = np.arange(len(series))
        features["Month"] = series["Date"].dt.month
        features["Quarter"] = series["Date"].dt.quarter
        features["DayOfWeek"] = series["Date"].dt.dayofweek

        features["Lag1"] = series["Revenue"].shift(1)
        features["Lag2"] = series["Revenue"].shift(2)
        features["Lag3"] = series["Revenue"].shift(3)

        features["RollingMean"] = (
            series["Revenue"].shift(1).rolling(3).mean()
        )

        return features

    features = create_features(historical)

    training_data = pd.concat(
        [features, historical["Revenue"]],
        axis=1
    ).dropna()

    X = training_data.drop(columns=["Revenue"])
    y = training_data["Revenue"]

    if len(X) < 3:
        raise ValueError("Not enough data for model training.")

    # Chronological evaluation
    split = max(2, int(len(X) * 0.8))

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]
    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    if model_type == "linear":
        model = LinearRegression()

    elif model_type == "random_forest":
        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            max_depth=5
        )

    else:
        raise ValueError(
            "Choose linear or random_forest model."
        )

    # Evaluate on unseen future observations
    model.fit(X_train, y_train)

    if len(X_test) > 0:
        test_predictions = np.maximum(
            model.predict(X_test), 0
        )

        mae = mean_absolute_error(y_test, test_predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, test_predictions)
        )

        actual_total = y_test.sum()

        if actual_total != 0:
            wape = (
                np.abs(y_test.values - test_predictions).sum()
                / np.abs(y_test.values).sum()
            ) * 100
        else:
            wape = None

    else:
        mae = None
        rmse = None
        wape = None

    # Retrain on all available historical data
    model.fit(X, y)

    # Generate future forecast recursively
    forecast_history = historical.copy()

    last_date = historical["Date"].iloc[-1]

    forecast_dates = pd.date_range(
        start=last_date,
        periods=periods + 1,
        freq=frequency
    )[1:]

    forecast_values = []

    for i, future_date in enumerate(forecast_dates):

        combined = pd.concat([
            forecast_history,
            pd.DataFrame([{
                "Date": future_date,
                "Revenue": np.nan
            }])
        ], ignore_index=True)

        row_index = len(combined) - 1

        row = pd.DataFrame({
            "Time": [row_index],
            "Month": [future_date.month],
            "Quarter": [future_date.quarter],
            "DayOfWeek": [future_date.dayofweek],
            "Lag1": [combined["Revenue"].iloc[-2]],
            "Lag2": [
                combined["Revenue"].iloc[-3]
                if len(combined) >= 3 else 0
            ],
            "Lag3": [
                combined["Revenue"].iloc[-4]
                if len(combined) >= 4 else 0
            ],
            "RollingMean": [
                combined["Revenue"].iloc[:-1].tail(3).mean()
            ]
        })

        prediction = max(
            0,
            float(model.predict(row)[0])
        )

        forecast_values.append(prediction)

        forecast_history = pd.concat([
            forecast_history,
            pd.DataFrame([{
                "Date": future_date,
                "Revenue": prediction
            }])
        ], ignore_index=True)

    forecast = pd.DataFrame({
        "Date": forecast_dates,
        "Forecasted_Revenue": forecast_values
    })

    # Business insights
    average_revenue = historical["Revenue"].mean()

    forecast_average = forecast["Forecasted_Revenue"].mean()

    historical_total = historical["Revenue"].sum()

    forecast_total = forecast["Forecasted_Revenue"].sum()

    growth_percentage = (
        (forecast_average - average_revenue)
        / average_revenue * 100
        if average_revenue != 0 else 0
    )

    insights = {
        "Historical Total Revenue": round(
            float(historical_total), 2
        ),
        "Historical Average Revenue": round(
            float(average_revenue), 2
        ),
        "Forecast Total Revenue": round(
            float(forecast_total), 2
        ),
        "Forecast Average Revenue": round(
            float(forecast_average), 2
        ),
        "Expected Average Growth (%)": round(
            float(growth_percentage), 2
        ),
        "Forecast Periods": periods,
        "Model": model_type
    }

    return {
        "historical": historical,
        "forecast": forecast,
        "insights": insights,
        "metrics": {
            "MAE": mae,
            "RMSE": rmse,
            "WAPE_Percentage": wape
        }
    }


# --------------------------------------------------
# OPTIONAL HELPER FUNCTION
# --------------------------------------------------

def detect_business_columns(df):
    """Suggest date and revenue columns."""

    date_keywords = [
        "date", "order_date", "sales_date",
        "transaction_date", "timestamp"
    ]

    revenue_keywords = [
        "revenue", "sales", "total_sales",
        "amount", "sales_amount",
        "total_revenue"
    ]

    date_column = None
    revenue_column = None

    for column in df.columns:
        name = str(column).lower().strip()

        if date_column is None and name in date_keywords:
            date_column = column

        if revenue_column is None and name in revenue_keywords:
            revenue_column = column

    return {
        "date_column": date_column,
        "revenue_column": revenue_column
    }
