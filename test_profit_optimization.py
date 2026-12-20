
import pandas as pd

from agents.profit_optimization import run_profit_optimization

df = pd.DataFrame({
    "Product": [
        "Laptop", "Mobile", "Tablet",
        "Laptop", "Mobile", "Tablet"
    ],
    "Revenue": [
        50000, 30000, 20000,
        60000, 35000, 25000
    ],
    "Cost": [
        35000, 22000, 18000,
        40000, 24000, 20000
    ],
    "Quantity": [
        10, 15, 12, 12, 18, 14
    ]
})

result = run_profit_optimization(df)

print("\nBUSINESS PROFIT SUMMARY")
print(result["summary"])

print("\nPRODUCT PROFITABILITY")
print(result["product_analysis"])

print("\nBUSINESS RECOMMENDATIONS")

for recommendation in result["recommendations"]:
    print("-", recommendation)
