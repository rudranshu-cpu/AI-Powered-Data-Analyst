
import pandas as pd

from agents.automated_analysis import detect_data_patterns

data = {
    "Sales": [100, 200, 300, 400, 500],
    "Revenue": [200, 400, 600, 800, 1000],
    "Constant": [1, 1, 1, 1, 1],
    "City": ["Delhi", "Mumbai", "Pune", "Delhi", "Mumbai"],
    "Date": [
        "2026-01-01",
        "2026-02-01",
        "2026-03-01",
        "2026-04-01",
        "2026-05-01"
    ]
}

df = pd.DataFrame(data)

patterns = detect_data_patterns(df)

print("\nAUTOMATIC DATA PATTERN DETECTION")

for pattern_name, results in patterns.items():
    print(f"\n{pattern_name}:")
    print(results)
