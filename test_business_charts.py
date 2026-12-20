
import pandas as pd

from agents.business_charts import generate_all_business_charts

df = pd.DataFrame({
    "Date": [
        "2026-01-01", "2026-01-05",
        "2026-02-01", "2026-02-05",
        "2026-03-01", "2026-03-05"
    ],
    "Product": [
        "Laptop", "Mobile",
        "Laptop", "Mobile",
        "Headphones", "Laptop"
    ],
    "Revenue": [
        50000, 30000, 55000,
        35000, 15000, 60000
    ],
    "Cost": [
        35000, 20000, 38000,
        23000, 9000, 40000
    ],
    "Quantity": [5, 10, 6, 12, 15, 7]
})

charts = generate_all_business_charts(df)

print("\nADVANCED BUSINESS CHART TEST")
print("============================")

for name, chart in charts.items():
    if chart is not None:
        print(f"{name}: Generated successfully")
    else:
        print(f"{name}: Not available for this dataset")

print("\nTEST COMPLETED SUCCESSFULLY")
