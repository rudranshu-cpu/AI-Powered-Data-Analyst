
import pandas as pd
from datetime import datetime, timedelta

# Import all five agents
from agents.business_forecasting import business_revenue_forecast
from agents.scenario_analysis import run_what_if_analysis
from agents.profit_optimization import run_profit_optimization
from agents.demand_sales_optimization import run_demand_sales_optimization
from agents.ai_business_advisor import (
    check_ollama_status,
    generate_business_advice
)

# ==========================================
# CREATE SAMPLE BUSINESS DATASET
# ==========================================

data = []

products = ["Laptop", "Mobile", "Headphones"]

for i in range(30):
    product = products[i % 3]
    quantity = 5 + (i % 10)
    price = {
        "Laptop": 50000,
        "Mobile": 20000,
        "Headphones": 3000
    }[product]

    revenue = quantity * price
    cost = revenue * 0.70

    data.append({
        "Date": datetime(2026, 1, 1) + timedelta(days=i),
        "Product": product,
        "Quantity": quantity,
        "Revenue": revenue,
        "Cost": cost
    })

df = pd.DataFrame(data)

print("\n====================================")
print("AI BUSINESS AGENTS TESTING")
print("====================================")

print("\nSample dataset:")
print(df.head())

# ==========================================
# TEST 1: BUSINESS FORECASTING
# ==========================================

print("\n1. BUSINESS FORECASTING")

try:
    forecast_result = business_revenue_forecast(
        df,
        date_column="Date",
        revenue_column="Revenue",
        periods=7,
        frequency="D",
        model_type="linear"
    )

    print(forecast_result["forecast"])
    print("\nForecast Metrics:")
    print(forecast_result["metrics"])

    print("BUSINESS FORECASTING: PASSED")

except Exception as e:
    forecast_result = None
    print("BUSINESS FORECASTING FAILED:", e)

# ==========================================
# TEST 2: SCENARIO ANALYSIS
# ==========================================

print("\n2. SCENARIO ANALYSIS")

try:
    scenario_result = run_what_if_analysis(
        df,
        revenue_column="Revenue",
        cost_column="Cost",
        price_change_pct=10,
        quantity_change_pct=5,
        cost_change_pct=3
    )

    print(scenario_result["results"])

    print("SCENARIO ANALYSIS: PASSED")

except Exception as e:
    scenario_result = None
    print("SCENARIO ANALYSIS FAILED:", e)

# ==========================================
# TEST 3: PROFIT OPTIMIZATION
# ==========================================

print("\n3. PROFIT OPTIMIZATION")

try:
    profit_result = run_profit_optimization(
        df,
        revenue_column="Revenue",
        cost_column="Cost",
        product_column="Product",
        quantity_column="Quantity"
    )

    print("\nProfit Summary:")
    print(profit_result["summary"])

    print("\nProduct Analysis:")
    print(profit_result["product_analysis"])

    print("\nRecommendations:")
    for recommendation in profit_result["recommendations"]:
        print("-", recommendation)

    print("PROFIT OPTIMIZATION: PASSED")

except Exception as e:
    profit_result = None
    print("PROFIT OPTIMIZATION FAILED:", e)

# ==========================================
# TEST 4: DEMAND & SALES OPTIMIZATION
# ==========================================

print("\n4. DEMAND & SALES OPTIMIZATION")

try:
    demand_result = run_demand_sales_optimization(
        df,
        product_column="Product",
        quantity_column="Quantity",
        revenue_column="Revenue",
        date_column="Date",
        lead_time_days=7,
        review_period_days=7
    )

    print("\nDemand Summary:")
    print(demand_result["summary"])

    print("\nInventory Planning:")
    print(demand_result["inventory_analysis"])

    print("\nSales Trends:")
    print(demand_result["sales_trend"])

    print("\nRecommendations:")
    for recommendation in demand_result["recommendations"]:
        print("-", recommendation)

    print("DEMAND & SALES OPTIMIZATION: PASSED")

except Exception as e:
    demand_result = None
    print("DEMAND & SALES OPTIMIZATION FAILED:", e)

# ==========================================
# TEST 5: AI BUSINESS ADVISOR
# ==========================================

print("\n5. AI BUSINESS ADVISOR")

try:
    ollama_status = check_ollama_status()

    print("Ollama Status:")
    print(ollama_status)

    if ollama_status.get("connected") and ollama_status.get("model_available"):
        advisor_result = generate_business_advice(
            {
                "profit_analysis": profit_result,
                "demand_analysis": demand_result,
                "scenario_analysis": scenario_result,
                "forecast_metrics": (
                    forecast_result["metrics"]
                    if forecast_result else None
                )
            },
            question="Review the business performance and suggest practical improvements."
        )

        print("\nAI BUSINESS ADVICE:")
        print(advisor_result["advice"])

        if advisor_result["success"]:
            print("AI BUSINESS ADVISOR: PASSED")
        else:
            print("AI BUSINESS ADVISOR: NEEDS ATTENTION")

    else:
        print("Ollama or the configured model is unavailable.")
        print("Install/start Ollama and check your configured model.")
        print("AI BUSINESS ADVISOR: NOT TESTED")

except Exception as e:
    print("AI BUSINESS ADVISOR FAILED:", e)

# ==========================================
# FINAL TEST SUMMARY
# ==========================================

print("\n====================================")
print("ALL FIVE AGENT TESTS COMPLETED")
print("====================================")
