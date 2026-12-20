
# ==========================================
# AI PREDICTIVE ANALYTICS AGENT
# ==========================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 1. DETECT OR CALCULATE REVENUE
# ==========================================

def prepare_revenue_data(df):

    data = df.copy()

    revenue_names = [
        "revenue",
        "total_revenue",
        "revenue_amount",
        "sales_revenue",
        "total_sales_amount",
        "total_amount",
        "order_value",
        "transaction_amount"
    ]

    normalized = {
        str(col).strip().lower().replace(" ", "_"): col
        for col in data.columns
    }

    for name in revenue_names:
        if name in normalized:
            return data, normalized[name]

    price_names = [
        "price",
        "unit_price",
        "selling_price",
        "product_price"
    ]

    quantity_names = [
        "quantity",
        "qty",
        "units_sold",
        "order_quantity"
    ]

    price_col = next(
        (normalized[name] for name in price_names
         if name in normalized), None
    )

    quantity_col = next(
        (normalized[name] for name in quantity_names
         if name in normalized), None
    )

    if price_col and quantity_col:

        price = pd.to_numeric(
            data[price_col], errors="coerce"
        )

        quantity = pd.to_numeric(
            data[quantity_col], errors="coerce"
        )

        data["Estimated_Revenue"] = price * quantity

        return data, "Estimated_Revenue"

    return data, None


# ==========================================
# 2. PREDICTIVE ANALYSIS
# ==========================================

def run_predictive_analysis(df, target_column):

    try:

        if df is None or df.empty:
            raise ValueError("Dataset is empty.")

        if target_column not in df.columns:
            raise ValueError("Selected target column not found.")

        data = df.copy()

        # Replace infinite values
        data = data.replace([np.inf, -np.inf], np.nan)

        # Remove rows without target values
        data = data.dropna(subset=[target_column])

        if len(data) < 10:
            raise ValueError(
                "At least 10 valid records are required."
            )

        # Target and features
        y = data[target_column]
        X = data.drop(columns=[target_column])

        # Remove empty and constant columns
        X = X.dropna(axis=1, how="all")
        X = X.loc[:, X.nunique(dropna=False) > 1]

        if X.empty:
            raise ValueError("No useful input features found.")

        # Convert date columns into numerical features
        date_columns = []

        for col in X.columns:

            if pd.api.types.is_datetime64_any_dtype(X[col]):

                date_columns.append(col)

        for col in date_columns:

            X[col + "_year"] = X[col].dt.year
            X[col + "_month"] = X[col].dt.month
            X[col + "_day"] = X[col].dt.day
            X[col + "_weekday"] = X[col].dt.dayofweek

            X = X.drop(columns=[col])

        # Determine prediction type
        unique_values = y.nunique()

        is_classification = (
            not pd.api.types.is_numeric_dtype(y)
            or unique_values <= 10
        )

        if is_classification:

            if unique_values < 2:
                raise ValueError(
                    "Classification needs at least two classes."
                )

            if y.value_counts().min() < 2:
                raise ValueError(
                    "Each class needs at least two records."
                )

            model = RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced"
            )

            prediction_type = "Classification"

        else:

            model = RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            )

            prediction_type = "Regression"

        # Identify numerical and categorical columns
        numeric_columns = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_columns = [
            col for col in X.columns
            if col not in numeric_columns
        ]

        transformers = []

        if numeric_columns:

            numeric_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median"))
            ])

            transformers.append(
                ("numeric", numeric_pipeline, numeric_columns)
            )

        if categorical_columns:

            categorical_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ])

            transformers.append(
                ("categorical",
                 categorical_pipeline,
                 categorical_columns)
            )

        preprocessor = ColumnTransformer(
            transformers=transformers
        )

        # Complete machine learning pipeline
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        # Split training and testing data
        stratify_data = None

        if is_classification:
            test_count = int(np.ceil(len(X) * 0.25))

            if (
                y.value_counts().min() >= 2
                and test_count >= unique_values
                and len(X) - test_count >= unique_values
            ):
                stratify_data = y

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=stratify_data
        )

        # Train model
        pipeline.fit(X_train, y_train)

        # Generate predictions
        predictions = pipeline.predict(X_test)

        # Results
        results = pd.DataFrame({
            "Actual": y_test.values,
            "Predicted": predictions
        })

        # Evaluation
        metrics = {}

        if is_classification:

            metrics["Accuracy"] = accuracy_score(
                y_test, predictions
            )

            metrics["Precision"] = precision_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )

            metrics["Recall"] = recall_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )

            metrics["F1 Score"] = f1_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )

        else:

            metrics["MAE"] = mean_absolute_error(
                y_test, predictions
            )

            metrics["RMSE"] = np.sqrt(
                mean_squared_error(y_test, predictions)
            )

            metrics["R2 Score"] = r2_score(
                y_test, predictions
            )

        # Feature importance
        feature_importance = pd.DataFrame()

        try:

            names = pipeline.named_steps[
                "preprocessor"
            ].get_feature_names_out()

            importance = pipeline.named_steps[
                "model"
            ].feature_importances_

            feature_importance = pd.DataFrame({
                "Feature": names,
                "Importance": importance
            }).sort_values(
                by="Importance",
                ascending=False
            ).head(15)

        except Exception:
            pass

        return {
            "success": True,
            "prediction_type": prediction_type,
            "target": target_column,
            "metrics": metrics,
            "predictions": results,
            "feature_importance": feature_importance,
            "training_rows": len(X_train),
            "testing_rows": len(X_test)
        }

    except Exception as e:

        return {
            "success": False,
            "error": str(e)
        }
