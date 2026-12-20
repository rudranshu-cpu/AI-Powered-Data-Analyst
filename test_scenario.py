
import pandas as pd

from agents.scenario_analysis import run_what_if_analysis

df = pd.DataFrame({
    "Revenue": [10000, 15000, 20000],
    "Cost": [6000, 9000, 12000]
})

result = run_what_if_analysis(
    df,
    revenue_column="Revenue",
    cost_column="Cost",
    price_change_pct=10,
    quantity_change_pct=20,
    cost_change_pct=5
)

print("\nWHAT-IF SCENARIO RESULTS")
print(result["results"])

print("\nCurrent Revenue:", result["current_revenue"])
print("Scenario Revenue:", result["scenario_revenue"])
print("Current Profit:", result["current_profit"])
print("Scenario Profit:", result["scenario_profit"])
