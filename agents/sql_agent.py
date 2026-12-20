
import pandas as pd
import sqlglot
from sqlglot import exp
from sqlalchemy import text, inspect

from database.connection import get_database_engine


# 1. Validate SQL query
def validate_sql_query(query):

    if not query or not query.strip():
        raise ValueError("SQL query cannot be empty.")

    # Parse SQL using MySQL syntax
    statements = sqlglot.parse(query, read="mysql")

    # Allow only one SQL statement
    if len(statements) != 1 or statements[0] is None:
        raise ValueError("Only one SQL statement is allowed.")

    parsed_query = statements[0]

    # Allow SELECT statements only
    if not isinstance(parsed_query, exp.Select):
        raise ValueError("Only SELECT queries are allowed.")

    # Block potentially unsafe MySQL operations
    forbidden_patterns = [
        "FOR UPDATE",
        "INTO OUTFILE",
        "INTO DUMPFILE",
        "LOCK IN SHARE MODE"
    ]

    normalized_query = query.upper()

    for pattern in forbidden_patterns:
        if pattern in normalized_query:
            raise ValueError("Unsafe SQL operation detected.")

    return True


# 2. Execute SQL query
def execute_sql_query(query, params=None):

    validate_sql_query(query)

    engine = get_database_engine()

    with engine.connect() as connection:

        result = connection.execute(
            text(query),
            params or {}
        )

        rows = result.fetchmany(500)

        columns = list(result.keys())

    df = pd.DataFrame(rows, columns=columns)

    return df


# 3. Retrieve database tables
def get_database_tables():

    engine = get_database_engine()

    inspector = inspect(engine)

    return inspector.get_table_names()


# 4. Retrieve table columns
def get_table_columns(table_name):

    engine = get_database_engine()

    inspector = inspect(engine)

    tables = inspector.get_table_names()

    if table_name not in tables:
        raise ValueError("Table does not exist.")

    columns = inspector.get_columns(table_name)

    return pd.DataFrame([
        {
            "Column": col["name"],
            "Data Type": str(col["type"]),
            "Nullable": col["nullable"],
            "Primary Key": col.get("primary_key", False)
        }
        for col in columns
    ])


# 5. Generate database schema overview
def get_database_schema():

    tables = get_database_tables()

    schema = {}

    for table in tables:

        columns_df = get_table_columns(table)

        schema[table] = columns_df

    return schema


# 6. Generate query summary
def get_query_summary(df):

    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "column_names": list(df.columns)
    }
