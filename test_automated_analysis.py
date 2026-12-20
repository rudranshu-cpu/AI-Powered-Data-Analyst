
import pandas as pd
import numpy as np

from agents.automated_analysis import generate_dataset_profile

data = {
    "Customer": ["A", "B", "C", "D", "A"],
    "Sales": [100, 200, 150, 300, 100],
    "Quantity": [2, 4, 3, 6, 2],
    "City": ["Delhi", "Mumbai", "Delhi", "Pune", "Delhi"]
}

df = pd.DataFrame(data)

profile = generate_dataset_profile(df)

print("\nDATASET PROFILE")
print("Total Rows:", profile["total_rows"])
print("Total Columns:", profile["total_columns"])

print("\nNumerical Columns:")
print(profile["numerical_columns"])

print("\nCategorical Columns:")
print(profile["categorical_columns"])

print("\nMissing Values:", profile["missing_values"])
print("Duplicate Rows:", profile["duplicate_rows"])

print("\nCOLUMN PROFILE")
print(profile["column_profile"])

print("\nNUMERICAL SUMMARY")
print(profile["numerical_summary"])

def detect_data_patterns(df):

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Please provide a valid DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    patterns = {
        "constant_columns": [],
        "high_cardinality_columns": [],
        "high_missing_columns": [],
        "highly_correlated_columns": [],
        "skewed_columns": [],
        "potential_date_columns": []
    }

    # 1. Constant columns
    for column in df.columns:
        if df[column].nunique(dropna=False) <= 1:
            patterns["constant_columns"].append(column)

    # 2. High-cardinality categorical columns
    categorical_columns = df.select_dtypes(
        include=["object", "category", "string"]
    ).columns

    for column in categorical_columns:
        unique_count = df[column].nunique(dropna=True)

        if unique_count > 50:
            patterns["high_cardinality_columns"].append(column)

    # 3. High missing-value columns
    missing_percentage = df.isnull().mean() * 100

    for column, percentage in missing_percentage.items():
        if percentage >= 30:
            patterns["high_missing_columns"].append({
                "column": column,
                "missing_percentage": round(percentage, 2)
            })

    # 4. Highly correlated numerical columns
    numeric_df = df.select_dtypes(include=np.number)

    if len(numeric_df.columns) >= 2:
        correlation = numeric_df.corr()

        for i in range(len(correlation.columns)):
            for j in range(i + 1, len(correlation.columns)):

                value = correlation.iloc[i, j]

                if pd.notna(value) and abs(value) >= 0.80:
                    patterns["highly_correlated_columns"].append({
                        "column_1": correlation.columns[i],
                        "column_2": correlation.columns[j],
                        "correlation": round(float(value), 3)
                    })

    # 5. Highly skewed numerical columns
    for column in numeric_df.columns:
        values = numeric_df[column].dropna()

        if len(values) >= 3 and values.nunique() > 1:
            skewness = values.skew()

            if abs(skewness) >= 1:
                patterns["skewed_columns"].append({
                    "column": column,
                    "skewness": round(float(skewness), 3)
                })

    # 6. Potential date columns
    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        try:
            converted = pd.to_datetime(
                df[column],
                errors="coerce"
            )

            valid_ratio = converted.notna().mean()

            if valid_ratio >= 0.80:
                if column not in patterns["potential_date_columns"]:
                    patterns["potential_date_columns"].append(column)

        except (ValueError, TypeError):
            pass

    return patterns
