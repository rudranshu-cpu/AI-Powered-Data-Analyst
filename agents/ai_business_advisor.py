
import json
import pandas as pd
import numpy as np
import ollama


MODEL_NAME = "qwen2.5:3b"


def make_json_safe(data):
    """Convert analysis results into JSON-compatible data."""

    if isinstance(data, pd.DataFrame):
        return data.head(30).to_dict(orient="records")

    if isinstance(data, pd.Series):
        return data.head(30).to_dict()

    if isinstance(data, dict):
        return {
            str(key): make_json_safe(value)
            for key, value in data.items()
        }

    if isinstance(data, (list, tuple)):
        return [make_json_safe(item) for item in data]

    if isinstance(data, (np.integer,)):
        return int(data)

    if isinstance(data, (np.floating,)):
        return float(data) if np.isfinite(data) else None

    if isinstance(data, (np.bool_,)):
        return bool(data)

    if isinstance(data, float):
        return data if np.isfinite(data) else None

    if pd.isna(data):
        return None

    if hasattr(data, "isoformat"):
        return data.isoformat()

    return data


def generate_business_advice(
    analysis_results,
    question=None,
    model_name=MODEL_NAME
):
    """
    Generate AI-powered business recommendations
    using locally installed Ollama.
    """

    if analysis_results is None:
        raise ValueError("Analysis results are required.")

    if not isinstance(analysis_results, dict):
        raise ValueError(
            "Analysis results must be provided as a dictionary."
        )

    if question is not None and not str(question).strip():
        raise ValueError("Please enter a business question.")

    safe_results = make_json_safe(analysis_results)

    results_text = json.dumps(
        safe_results,
        indent=2,
        ensure_ascii=False
    )

    if len(results_text) > 15000:
        results_text = results_text[:15000] + "\n[Data truncated]"

    user_question = question or (
        "Analyze the business performance and provide "
        "the most important recommendations."
    )

    prompt = f"""
You are an experienced Business Intelligence Analyst
and Business Strategy Advisor.

Analyze the following business analysis results.

BUSINESS DATA:
{results_text}

USER QUESTION:
{user_question}

Provide your response using this structure:

1. BUSINESS PERFORMANCE SUMMARY
2. IMPORTANT FINDINGS
3. REVENUE AND PROFIT ANALYSIS
4. BUSINESS RISKS
5. SALES IMPROVEMENT STRATEGIES
6. COST OPTIMIZATION SUGGESTIONS
7. ACTION PLAN

Instructions:
- Use the supplied data only.
- Never invent financial figures.
- Clearly distinguish facts from assumptions.
- Do not guarantee future revenue or profits.
- Give practical, understandable recommendations.
- If information is missing, mention it.
- Use Indian Rupees (INR) when currency is identifiable.
"""

    try:
        response = ollama.chat(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        advice = response["message"]["content"]

        if not advice or not advice.strip():
            raise ValueError("Ollama returned an empty response.")

        return {
            "success": True,
            "model": model_name,
            "question": user_question,
            "advice": advice.strip()
        }

    except Exception as error:
        raise RuntimeError(
            f"AI Business Advisor failed: {error}. "
            "Check that Ollama is running and the model "
            "is installed."
        ) from error


def check_ollama_status(model_name=MODEL_NAME):
    """Check Ollama availability and model installation."""

    try:
        models = ollama.list()

        installed_models = [
            item.model
            for item in models.models
        ]

        model_available = any(
            name.split(":")[0] == model_name.split(":")[0]
            for name in installed_models
        )

        return {
            "connected": True,
            "model_available": model_available,
            "model": model_name,
            "installed_models": installed_models
        }

    except Exception as error:
        return {
            "connected": False,
            "model_available": False,
            "model": model_name,
            "error": str(error)
        }
