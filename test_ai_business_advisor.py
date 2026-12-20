
from agents.ai_business_advisor import (
    generate_business_advice,
    check_ollama_status
)

# Sample business analysis results
business_data = {
    "Total Revenue": 220000,
    "Total Cost": 159000,
    "Total Profit": 61000,
    "Profit Margin (%)": 27.73,
    "Best Selling Product": "Mobile",
    "Lowest Demand Product": "Tablet",
    "Forecasted Revenue": 250000,
    "Potential Cost Savings": 7950
}

# Check Ollama connection
status = check_ollama_status()

print("\nOLLAMA STATUS")
print(status)

if status["connected"] and status["model_available"]:

    result = generate_business_advice(
        analysis_results=business_data,
        question=(
            "How can this business increase its profit "
            "and improve sales?"
        )
    )

    print("\nAI BUSINESS ADVISOR")
    print(result["advice"])

else:
    print(
        "\nPlease start Ollama and ensure qwen2.5:3b "
        "is installed."
    )
