
import pandas as pd

from agents.executive_summary import generate_executive_summary

df = pd.DataFrame({
    "Date": [
        "2026-01-01",
        "2026-01-05",
        "2026-02-01",
        "2026-02-05"
    ],
    "Product": [
        "Laptop",
        "Mobile",
        "Laptop",
        "Headphones"
    ],
    "Revenue": [
        50000,
        30000,
        55000,
        15000
    ],
    "Cost": [
        35000,
        20000,
        38000,
        9000
    ],
    "Quantity": [5, 10, 6, 15]
})

summary = generate_executive_summary(df)

print(summary)

print("\nTEST COMPLETED SUCCESSFULLY")
