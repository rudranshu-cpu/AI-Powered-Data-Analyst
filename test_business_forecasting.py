
import pandas as pd

from agents.business_forecasting import (
    business_revenue_forecast,
    detect_business_columns
)

df = pd.DataFrame({
    "Date": pd.date_range(
        start="2026-01-01",
        periods=30,
        freq="D"
    ),
    "Revenue": [
        1000 + i * 100 for i in range(30)
    ]
})

print("Detected Columns:")
print(detect_business_columns(df))

result = business_revenue_forecast(
    df,
    date_column="Date",
    revenue_column="Revenue",
    periods=7,
    frequency="D",
    model_type="linear"
)

print("\nBUSINESS FORECAST")
print(result["forecast"])

print("\nBUSINESS INSIGHTS")
print(result["insights"])

print("\nMODEL EVALUATION")
print(result["metrics"])
