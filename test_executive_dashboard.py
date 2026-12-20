
import pandas as pd

from agents.executive_dashboard import generate_executive_kpis

df = pd.DataFrame({
    "Product": ["Laptop", "Mobile", "Headphones"],
    "Revenue": [50000, 30000, 10000],
    "Cost": [35000, 20000, 6000],
    "Quantity": [5, 10, 20]
})

result = generate_executive_kpis(df)

print("\nEXECUTIVE DASHBOARD KPI TEST")
print("============================")

for key, value in result.items():
    print(f"{key}: {value}")

print("\nTEST COMPLETED SUCCESSFULLY")
