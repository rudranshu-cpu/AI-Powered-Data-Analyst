
# ============================================================
# OLLAMA STRATEGIC BUSINESS RECOMMENDATIONS
# Step 18.4 - AI-Powered Data Analyst
# ============================================================

import json
import ollama


MODEL_NAME = "qwen2.5:3b"


def generate_strategic_recommendations(
    performance_data,
    risk_data,
    decision_data=None,
    model=MODEL_NAME
):
    """
    Generate strategic business recommendations using Ollama.

    Inputs:
        performance_data: Business performance analysis dictionary
        risk_data: Business risk and opportunity dictionary
        decision_data: Optional decision support dictionary
        model: Local Ollama model name
    """

    try:

        if not isinstance(performance_data, dict):
            return {
                "status": "error",
                "message": "Invalid performance analysis data."
            }

        if not isinstance(risk_data, dict):
            return {
                "status": "error",
                "message": "Invalid business risk analysis data."
            }

        if performance_data.get("status") == "error":
            return {
                "status": "error",
                "message": performance_data.get("message")
            }

        if risk_data.get("status") == "error":
            return {
                "status": "error",
                "message": risk_data.get("message")
            }

        # ----------------------------------------------------
        # PREPARE BUSINESS DATA
        # ----------------------------------------------------

        business_context = {
            "performance_analysis": performance_data,
            "risk_analysis": risk_data,
            "decision_support": decision_data or {}
        }

        business_json = json.dumps(
            business_context,
            indent=2,
            default=str
        )

        # ----------------------------------------------------
        # AI PROMPT
        # ----------------------------------------------------

        prompt = f"""
You are an experienced Business Intelligence Consultant.

Analyze the following business performance information.

BUSINESS DATA:
{business_json}

Generate a professional business decision report.

Include these sections:

1. EXECUTIVE SUMMARY
   Briefly explain the overall business situation.

2. REVENUE STRATEGY
   Explain how the business can improve revenue.

3. PROFIT OPTIMIZATION
   Suggest ways to improve profitability.

4. RISK MANAGEMENT
   Identify important risks and suggest corrective actions.

5. GROWTH OPPORTUNITIES
   Identify opportunities supported by the supplied data.

6. STRATEGIC ACTION PLAN
   Provide five practical actions management should consider.

7. MANAGEMENT CONCLUSION
   Give a short final recommendation.

IMPORTANT RULES:
- Use the supplied data only.
- Never invent financial figures or business facts.
- Clearly mention when information is unavailable.
- Distinguish observations from suggestions.
- Give practical, professional recommendations.
- Do not claim that correlation proves causation.
- Use clear headings and bullet points.
"""

        # ----------------------------------------------------
        # CALL LOCAL OLLAMA MODEL
        # ----------------------------------------------------

        response = ollama.chat(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional Business Intelligence "
                        "and Strategic Decision Support Consultant."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={
                "temperature": 0.3
            }
        )

        ai_report = response["message"]["content"].strip()

        if not ai_report:
            return {
                "status": "error",
                "message": "Ollama returned an empty response."
            }

        # ----------------------------------------------------
        # RETURN AI REPORT
        # ----------------------------------------------------

        return {
            "status": "success",
            "model": model,
            "recommendations": ai_report
        }

    except Exception as e:

        return {
            "status": "error",
            "message": (
                f"Strategic recommendation generation failed: {str(e)}"
            )
        }
