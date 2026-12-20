
import pandas as pd

from agents.automated_analysis import perform_statistical_analysis

# Sample dataset
data = {
    "Sales": [100, 200, 150, 300, 250],
    "Quantity": [2, 4, 3, 6, 5],
    "Revenue": [200, 800, 450, 1800, 1250],
    "City": ["Delhi", "Mumbai", "Delhi", "Pune", "Mumbai"],
    "Category": ["A", "B", "A", "C", "B"]
}

df = pd.DataFrame(data)

# Perform statistical analysis
results = perform_statistical_analysis(df)

print("\n========== NUMERICAL STATISTICS ==========")

print(results["numerical_statistics"].to_string(index=False))

print("\n========== CATEGORICAL STATISTICS ==========")

print(results["categorical_statistics"].to_string(index=False))
