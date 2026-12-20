
import pandas as pd
import numpy as np


def generate_data_quality_report(df):

    report = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values,
        "Missing Percentage": (
            df.isnull().mean().values * 100
        ).round(2),
        "Unique Values": df.nunique().values,
        "Data Type": df.dtypes.astype(str).values
    })

    return report


def remove_duplicates(df):

    return df.drop_duplicates().copy()


def handle_missing_values(df, strategy):

    cleaned_df = df.copy()

    for column in cleaned_df.columns:

        if cleaned_df[column].isnull().sum() == 0:
            continue

        if strategy == "Mean":
            if pd.api.types.is_numeric_dtype(cleaned_df[column]):
                cleaned_df[column] = cleaned_df[column].fillna(
                    cleaned_df[column].mean()
                )

        elif strategy == "Median":
            if pd.api.types.is_numeric_dtype(cleaned_df[column]):
                cleaned_df[column] = cleaned_df[column].fillna(
                    cleaned_df[column].median()
                )

        elif strategy == "Mode":
            mode_values = cleaned_df[column].mode()

            if not mode_values.empty:
                cleaned_df[column] = cleaned_df[column].fillna(
                    mode_values.iloc[0]
                )

        elif strategy == "Drop Rows":
            cleaned_df = cleaned_df.dropna()

    return cleaned_df


def detect_outliers(df):

    numeric_df = df.select_dtypes(include=np.number)

    results = []

    for column in numeric_df.columns:

        q1 = numeric_df[column].quantile(0.25)
        q3 = numeric_df[column].quantile(0.75)

        iqr = q3 - q1

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        outliers = (
            (numeric_df[column] < lower_limit) |
            (numeric_df[column] > upper_limit)
        )

        results.append({
            "Column": column,
            "Outliers": int(outliers.sum()),
            "Lower Limit": round(lower_limit, 2),
            "Upper Limit": round(upper_limit, 2)
        })

    return pd.DataFrame(results)
