
import re
from agents.llm_provider import ask_ollama


DATABASE_SCHEMA = """
Database: ai_data_analyst

Table: sales

Columns:
- sale_id
- product_name
- category
- quantity
- price
- city
- sale_date

Revenue calculation:
quantity * price
"""


def generate_sql(question):

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    prompt = f"""
You are an expert MySQL Data Analyst.

Your task is to convert natural language questions
into valid MySQL queries.

DATABASE SCHEMA:
{DATABASE_SCHEMA}

RULES:
1. Generate only valid MySQL SQL.
2. Use only the provided table and columns.
3. For revenue, calculate SUM(quantity * price).
4. Do not generate INSERT, UPDATE, DELETE or DROP.
5. Only generate SELECT queries.
6. Do not invent columns or tables.
7. Return SQL only, without explanations.

USER QUESTION:
{question}

MYSQL QUERY:
"""

    response = ask_ollama(prompt)

    if not isinstance(response, str):
        raise RuntimeError("Invalid response from Ollama.")

    if response.startswith("Ollama Error:"):
        raise RuntimeError(response)

    # Remove Markdown SQL code fences if present
    response = re.sub(
        r"```(?:sql)?",
        "",
        response,
        flags=re.IGNORECASE
    ).replace("```", "").strip()

    # Basic single-statement, read-only checks
    if not re.match(r"^(SELECT|WITH)\b", response, re.IGNORECASE):
        raise ValueError("AI did not generate a SELECT query.")

    if ";" in response.rstrip(";"):
        raise ValueError("Multiple SQL statements are not allowed.")

    forbidden = re.search(
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|"
        r"REPLACE|GRANT|REVOKE|CALL|LOAD_FILE|INTO\s+OUTFILE)\b",
        response,
        re.IGNORECASE
    )

    if forbidden:
        raise ValueError("Unsafe SQL operation detected.")

    return response.rstrip(";").strip()


if __name__ == "__main__":

    question = "What is my total sales revenue?"

    try:
        sql_query = generate_sql(question)

        print("\nGenerated SQL Query:\n")
        print(sql_query)

    except Exception as e:
        print("Error:", e)
