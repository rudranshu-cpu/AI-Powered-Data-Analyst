
from agents.nl_to_sql import generate_sql
from agents.sql_agent import execute_sql_query


def run_ai_data_analysis(question):

    try:
        print("\nGenerating SQL using Ollama...")

        # Step 1: Generate SQL
        sql_query = generate_sql(question)

        print("\nGenerated SQL:")
        print(sql_query)

        # Step 2: Execute SQL against MySQL
        print("\nExecuting SQL on MySQL...")

        results = execute_sql_query(sql_query)

        # Step 3: Display results
        print("\nQuery Results:")

        if results.empty:
            print("No records found.")
        else:
            print(results.to_string(index=False))

        print("\nAnalysis completed successfully!")

        return results

    except Exception as e:
        print("\nAnalysis failed!")
        print("Error:", e)

        return None


if __name__ == "__main__":

    question = "What is my total sales revenue?"

    run_ai_data_analysis(question)
