
import pandas as pd

from agents.demand_sales_optimization import (
    run_demand_sales_optimization
)

df = pd.DataFrame({
    "Date": pd.date_range(
        start="2026-01-01",
        periods=12,
        freq="D"
    ),
    "Product": [
        "Laptop", "Mobile", "Tablet",
        "Laptop", "Mobile", "Tablet",
        "Laptop", "Mobile", "Tablet",
        "Laptop", "Mobile", "Tablet"
    ],
    "Quantity": [
        10, 20, 5,
        12, 25, 6,
        15, 30, 4,
        18, 28, 7
    ],
    "Revenue": [
        50000, 30000, 10000,
        60000, 37500, 12000,
        75000, 45000, 8000,
        90000, 42000, 14000
    ]
})

result = run_demand_sales_optimization(
    df,
    product_column="Product",
    quantity_column="Quantity",
    revenue_column="Revenue",
    date_column="Date",
    lead_time_days=7,
    review_period_days=7
)

print("\nDEMAND & SALES SUMMARY")
print(result["summary"])

print("\nPRODUCT ANALYSIS")
print(result["product_analysis"])

print("\nINVENTORY PLANNING")
print(result["inventory_analysis"])

print("\nSALES TRENDS")
print(result["sales_trend"])

print("\nBUSINESS RECOMMENDATIONS")

for item in result["recommendations"]:
    print("-", item)
