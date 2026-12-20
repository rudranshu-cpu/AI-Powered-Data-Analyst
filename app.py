# ============================================================
# AI-POWERED DATA ANALYST
# COMPLETE MAIN APPLICATION
# Updated for current Streamlit width parameter
# ============================================================

import streamlit as st
import pandas as pd
import plotly.express as px
import sqlparse
import hashlib
import os

# ============================================================
# IMPORT AGENTS
# ============================================================
from utils.logger import get_logger
# ==========================================
# APPLICATION LOGGER
# ==========================================

logger = get_logger("AI_Powered_Data_Analyst")

logger.info("AI-Powered Data Analyst application started")
from agents.customer_segmentation import (
    perform_rfm_analysis,
    detect_customer_column,
    detect_transaction_date_column,
    detect_monetary_column
)

from agents.time_series_forecasting import (
    forecast_time_series,
    detect_date_column,
    detect_sales_column,
    detect_revenue_column
)

from agents.file_loader import load_document
from agents.insights import generate_insights
from agents.reporting import generate_pdf_report

from agents.data_cleaning import (
    generate_data_quality_report,
    remove_duplicates,
    handle_missing_values,
    detect_outliers
)

from agents.recommendations import generate_business_recommendations

from agents.predictive_analytics import (
    prepare_revenue_data,
    run_predictive_analysis
)

from agents.nl_to_sql import generate_sql
from agents.sql_agent import execute_sql_query

# Step 17: Automated analysis, anomaly detection and Ollama AI
# Optional imports keep the rest of the application usable if an agent
# has not been created yet; the relevant section will show a clear message.
try:
    from agents.automated_analysis import generate_complete_analysis
except Exception:
    logger.exception("An error occurred while processing the request")
    generate_complete_analysis = None

try:
    from agents.anomaly_detection import generate_anomaly_analysis
except Exception:
    logger.exception("An error occurred while processing the request")
    generate_anomaly_analysis = None

try:
    from agents.llm_provider import ask_ollama
except Exception:
    logger.exception("An error occurred while processing the request")
    ask_ollama = None

# Step 18: Advanced AI Business Intelligence and Decision Support
try:
    from agents.decision_support import analyze_business_performance
except Exception:
    logger.exception("An error occurred while processing the request")
    analyze_business_performance = None

try:
    from agents.business_performance import analyze_business_performance_details
except Exception:
    logger.exception("An error occurred while processing the request")
    analyze_business_performance_details = None

try:
    from agents.business_risk import detect_business_risks_and_opportunities
except Exception:
    logger.exception("An error occurred while processing the request")
    detect_business_risks_and_opportunities = None

try:
    from agents.strategic_recommendations import generate_strategic_recommendations
except Exception:
    logger.exception("An error occurred while processing the request")
    generate_strategic_recommendations = None


# Step 19: Advanced AI Business Optimization Agents
# Optional imports prevent one missing agent from stopping the whole app.
try:
    from agents.business_forecasting import (
        business_revenue_forecast, detect_business_columns
    )
except Exception:
    logger.exception("An error occurred while processing the request")
    business_revenue_forecast = None
    detect_business_columns = None

try:
    from agents.scenario_analysis import run_what_if_analysis
except Exception:
    logger.exception("An error occurred while processing the request")
    run_what_if_analysis = None

try:
    from agents.profit_optimization import run_profit_optimization
except Exception:
    logger.exception("An error occurred while processing the request")
    run_profit_optimization = None

try:
    from agents.demand_sales_optimization import run_demand_sales_optimization
except Exception:
    logger.exception("An error occurred while processing the request")
    run_demand_sales_optimization = None

try:
    from agents.ai_business_advisor import generate_business_advice
except Exception:
    logger.exception("An error occurred while processing the request")
    generate_business_advice = None



# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI-Powered Data Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

DEFAULTS = {
    "dataset_id": None,
    "uploaded_df": None,
    "insights": None,
    "pdf_report": None,
    "cleaned_df": None,
    "sql_results": None,
    "generated_sql": None,
    "business_recommendations": None,
    "predictive_result": None,
    "time_series_result": None,
    "automated_analysis_result": None,
    "anomaly_analysis_result": None,
    "ollama_analysis_result": None,
    "decision_support_result": None,
    "business_performance_result": None,
    "business_risk_result": None,
    "strategic_recommendations_result": None,
    "business_forecast_result": None,
    "scenario_analysis_result": None,
    "profit_optimization_result": None,
    "demand_sales_optimization_result": None,
    "ai_business_advice_result": None
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# APPLICATION HEADER
# ============================================================

st.title("🤖 AI-Powered Data Analyst")

st.markdown(
    """
    Upload your documents and automatically analyze,
    clean, visualize, and understand your data using AI.

    **Supported formats:** CSV, JSON, Excel, PDF, TXT and DOCX.
    """
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Data Analyst Settings")

st.sidebar.info(
    "Upload a supported document to start your analysis."
)

st.sidebar.markdown(
    """
    ### Available Features

    - 📊 Dataset Overview
    - 📈 Business Intelligence Dashboard
    - 🧠 AI Insights
    - ⚡ Automated Data Analysis
    - 🚨 AI Anomaly Detection
    - 🦙 Ollama AI Analysis
    - 🏢 AI Business Decision Support
    - 🚀 Business Forecasting & Optimization Agents
    - 📄 PDF Reports
    - 🔍 Data Quality
    - 🧹 Data Cleaning
    - 🚨 Outlier Detection
    - 📈 Data Visualization
    - 🔥 Correlation Heatmap
    - 🤖 SQL Assistant
    - 💼 Business Recommendations
    - 🔮 Predictive Analytics
    - 📈 Monthly Sales & Revenue Forecasting
    - 📂 Multiple Document Formats
    """
)


# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "📂 Upload Your Documents",
    type=["csv", "json", "xlsx", "xls", "pdf", "txt", "docx"],
    help="Upload CSV, JSON, Excel, PDF, TXT or Word documents."
)


# ============================================================
# PROCESS UPLOADED DOCUMENT
# ============================================================

if uploaded_file is not None:
    try:
        file_bytes = uploaded_file.getvalue()

        dataset_id = hashlib.sha256(file_bytes).hexdigest()

        df, file_type = load_document(uploaded_file)

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "The file loader must return a pandas DataFrame."
            )

        if df.empty:
            st.warning(
                "No data could be extracted from this document."
            )

        else:
            # ------------------------------------------------
            # RESET RESULTS FOR NEW DATASET
            # ------------------------------------------------

            if st.session_state["dataset_id"] != dataset_id:
                st.session_state["dataset_id"] = dataset_id
                st.session_state["insights"] = None
                st.session_state["pdf_report"] = None
                st.session_state["cleaned_df"] = None
                st.session_state["business_recommendations"] = None
                st.session_state["predictive_result"] = None
                st.session_state["time_series_result"] = None
                st.session_state["sql_results"] = None
                st.session_state["generated_sql"] = None
                st.session_state["automated_analysis_result"] = None
                st.session_state["anomaly_analysis_result"] = None
                st.session_state["ollama_analysis_result"] = None
                st.session_state["decision_support_result"] = None
                st.session_state["business_performance_result"] = None
                st.session_state["business_risk_result"] = None
                st.session_state["strategic_recommendations_result"] = None
                st.session_state["business_forecast_result"] = None
                st.session_state["scenario_analysis_result"] = None
                st.session_state["profit_optimization_result"] = None
                st.session_state["demand_sales_optimization_result"] = None
                st.session_state["ai_business_advice_result"] = None

            st.session_state["uploaded_df"] = df

            logger.info(
    "Dataset uploaded successfully: %s | Rows: %s | Columns: %s",
    uploaded_file.name,
    df.shape[0],
    df.shape[1]
)

            # ------------------------------------------------
            # UPLOAD SUCCESS MESSAGE
            # ------------------------------------------------

            st.success(
                f"{file_type} document uploaded successfully!"
            )

            st.subheader("📄 Extracted Document Data")
            st.write(f"File name: {uploaded_file.name}")
            st.write(f"File format: {file_type}")
            st.write(f"Total rows: {len(df)}")
            st.write(f"Total columns: {len(df.columns)}")

            st.dataframe(
                df.head(20),
                width="stretch"
            )

            # =================================================
            # DATASET OVERVIEW
            # =================================================

            st.divider()
            st.header("📊 Dataset Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Rows", df.shape[0])
            col2.metric("Total Columns", df.shape[1])
            col3.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )
            col4.metric(
                "Duplicate Rows",
                int(df.duplicated().sum())
            )

            st.subheader("Dataset Preview")
            st.dataframe(
                df.head(10),
                width="stretch"
            )

            # =================================================
            # STEP 16: ADVANCED BUSINESS INTELLIGENCE DASHBOARD
            # =================================================

            st.divider()
            st.header("📊 Advanced Business Intelligence Dashboard")
            st.caption(
                "Explore your uploaded dataset with interactive filters, "
                "dynamic KPIs and category-level analysis."
            )

            dashboard_df = df.copy()

            # Interactive categorical filters. Filters affect this
            # dashboard only; the original dataset and other agents remain unchanged.
            dashboard_categories = dashboard_df.select_dtypes(
                include=["object", "category", "bool", "string"]
            ).columns.tolist()

            filterable_categories = [
                column for column in dashboard_categories
                if dashboard_df[column].nunique(dropna=True) <= 100
            ]

            with st.expander("🎛️ Dashboard Filters", expanded=True):
                if filterable_categories:
                    filter_columns = st.multiselect(
                        "Choose categorical columns to filter",
                        options=filterable_categories,
                        default=[],
                        key="bi_filter_columns"
                    )

                    filter_widgets = st.columns(
                        min(3, max(1, len(filter_columns)))
                    )

                    for index, column in enumerate(filter_columns):
                        options = sorted(
                            dashboard_df[column]
                            .dropna()
                            .astype(str)
                            .unique()
                            .tolist()
                        )
                        selected_values = filter_widgets[
                            index % len(filter_widgets)
                        ].multiselect(
                            f"Filter {column}",
                            options=options,
                            default=options,
                            key=f"bi_filter_{column}"
                        )

                        # An empty selection intentionally means no rows
                        # for that filter, rather than silently removing it.
                        dashboard_df = dashboard_df[
                            dashboard_df[column].astype(str).isin(selected_values)
                            if selected_values
                            else dashboard_df[column].isna()
                        ]
                else:
                    st.info(
                        "No low-cardinality categorical columns were found. "
                        "You can still explore numerical KPIs below."
                    )

            numeric_dashboard_columns = dashboard_df.select_dtypes(
                include="number"
            ).columns.tolist()

            # KPI cards use only actual fields from the uploaded data.
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric("Filtered Records", f"{len(dashboard_df):,}")
            kpi2.metric("Columns", f"{dashboard_df.shape[1]:,}")
            kpi3.metric(
                "Missing Cells",
                f"{int(dashboard_df.isna().sum().sum()):,}"
            )
            kpi4.metric(
                "Duplicate Rows",
                f"{int(dashboard_df.duplicated().sum()):,}"
            )

            if dashboard_df.empty:
                st.warning(
                    "No rows match the selected dashboard filters. "
                    "Adjust the filters to continue."
                )
            else:
                if numeric_dashboard_columns:
                    st.subheader("💡 Dynamic Metric Analysis")
                    metric_column = st.selectbox(
                        "Select a numerical metric",
                        numeric_dashboard_columns,
                        key="bi_metric_column"
                    )
                    aggregation = st.selectbox(
                        "Select metric calculation",
                        ["Sum", "Average", "Median", "Maximum", "Minimum"],
                        key="bi_metric_aggregation"
                    )

                    metric_values = pd.to_numeric(
                        dashboard_df[metric_column], errors="coerce"
                    ).dropna()

                    if metric_values.empty:
                        st.info("The selected metric has no valid numeric values.")
                    else:
                        aggregation_functions = {
                            "Sum": metric_values.sum,
                            "Average": metric_values.mean,
                            "Median": metric_values.median,
                            "Maximum": metric_values.max,
                            "Minimum": metric_values.min
                        }
                        metric_value = aggregation_functions[aggregation]()
                        metric_label = f"{aggregation} {metric_column}"
                        st.metric(metric_label, f"{metric_value:,.2f}")

                        st.subheader("📈 Business Performance Breakdown")
                        if dashboard_categories:
                            groupable_columns = [
                                column for column in dashboard_categories
                                if dashboard_df[column].nunique(dropna=True) <= 100
                            ]
                        else:
                            groupable_columns = []

                        if groupable_columns:
                            chart_col1, chart_col2 = st.columns(2)
                            with chart_col1:
                                dimension = st.selectbox(
                                    "Group metric by",
                                    groupable_columns,
                                    key="bi_group_dimension"
                                )
                            with chart_col2:
                                dashboard_chart_type = st.selectbox(
                                    "Dashboard chart type",
                                    ["Bar", "Line", "Pie"],
                                    key="bi_chart_type"
                                )

                            grouped = dashboard_df[[dimension, metric_column]].copy()
                            grouped[metric_column] = pd.to_numeric(
                                grouped[metric_column], errors="coerce"
                            )
                            grouped = grouped.dropna(subset=[metric_column])
                            grouped[dimension] = grouped[dimension].fillna(
                                "Missing"
                            ).astype(str)
                            grouped = (
                                grouped.groupby(dimension, as_index=False)[metric_column]
                                .sum()
                                .sort_values(metric_column, ascending=False)
                            )

                            if grouped.empty:
                                st.info("There is no data to plot for this selection.")
                            else:
                                top_group = grouped.iloc[0]
                                st.subheader("📝 Executive Summary")
                                st.write(
                                    f"Among the displayed groups, **{top_group[dimension]}** "
                                    f"has the highest total **{metric_column}** "
                                    f"({top_group[metric_column]:,.2f}). "
                                    f"This summary is calculated from the currently filtered data."
                                )

                            if not grouped.empty and dashboard_chart_type == "Bar":
                                chart = px.bar(
                                    grouped,
                                    x=dimension,
                                    y=metric_column,
                                    title=f"{metric_column} by {dimension}",
                                    template="plotly_white",
                                    text_auto=".2s"
                                )
                                st.plotly_chart(chart, width='stretch')
                            elif not grouped.empty and dashboard_chart_type == "Line":
                                chart = px.line(
                                    grouped,
                                    x=dimension,
                                    y=metric_column,
                                    title=f"{metric_column} by {dimension}",
                                    markers=True,
                                    template="plotly_white"
                                )
                                st.plotly_chart(chart, width='stretch')
                            elif not grouped.empty:
                                chart = px.pie(
                                    grouped,
                                    names=dimension,
                                    values=metric_column,
                                    title=f"Share of {metric_column} by {dimension}",
                                    hole=0.35,
                                    template="plotly_white"
                                )
                                st.plotly_chart(chart, width='stretch')

                            with st.expander("View grouped dashboard data"):
                                st.dataframe(grouped, width='stretch')
                        else:
                            st.info(
                                "No categorical grouping column is available. "
                                "Use the Advanced Data Visualization section below "
                                "to explore numerical columns."
                            )
                else:
                    st.info(
                        "This dataset has no numerical columns, so numeric "
                        "business KPIs and metric charts cannot be calculated. "
                        "The record, missing-cell and duplicate KPIs are still available."
                    )

                st.download_button(
                    "📥 Download Filtered Dashboard Data (CSV)",
                    data=dashboard_df.to_csv(index=False).encode("utf-8"),
                    file_name="filtered_dashboard_data.csv",
                    mime="text/csv",
                    key="download_bi_filtered_data"
                )

            # =================================================
            # AI-POWERED DATA ANALYSIS
            # =================================================

            st.divider()
            st.header("🧠 AI-Powered Data Analysis")

            if st.button(
                "🚀 Generate AI Insights",
                key="generate_insights_button"
            ):
                with st.spinner("AI is analyzing your dataset..."):
                    try:
                        insights = generate_insights(df)

                        if isinstance(insights, str):
                            insights = [insights]
                        elif insights is None:
                            insights = []
                        else:
                            insights = list(insights)

                        st.session_state["insights"] = insights

                        st.success(
                            "AI analysis completed successfully!"
                        )

                    except Exception as e:
                        logger.exception("An error occurred while processing the request")
                        st.error(f"AI analysis failed: {e}")

            # -------------------------------------------------
            # DISPLAY AI INSIGHTS
            # -------------------------------------------------

            if st.session_state["insights"] is not None:
                st.subheader("📌 Generated Insights")

                if st.session_state["insights"]:
                    for insight in st.session_state["insights"]:
                        st.write(f"• {insight}")
                else:
                    st.info("No insights were generated.")

                # =============================================
                # PDF REPORT GENERATION
                # =============================================

                st.divider()
                st.subheader("📄 PDF Report Generation")

                if st.button(
                    "Generate PDF Report",
                    key="generate_pdf_button"
                ):
                    try:
                        with st.spinner("Generating PDF report..."):
                            report_path = generate_pdf_report(
                                df,
                                st.session_state["insights"]
                            )

                            if isinstance(report_path, bytes):
                                pdf_data = report_path

                            elif isinstance(report_path, bytearray):
                                pdf_data = bytes(report_path)

                            elif (
                                isinstance(report_path, (str, os.PathLike))
                                and os.path.isfile(report_path)
                            ):
                                with open(report_path, "rb") as file:
                                    pdf_data = file.read()

                            else:
                                raise ValueError(
                                    "PDF generator did not return "
                                    "a valid file path or PDF bytes."
                                )

                            st.session_state["pdf_report"] = pdf_data

                        st.success(
                            "PDF report generated successfully!"
                        )

                    except Exception as e:
                        logger.exception("An error occurred while processing the request")
                        st.error(f"PDF generation failed: {e}")

                if st.session_state["pdf_report"] is not None:
                    st.download_button(
                        label="📥 Download PDF Report",
                        data=st.session_state["pdf_report"],
                        file_name="AI_Data_Analysis_Report.pdf",
                        mime="application/pdf",
                        key="download_pdf_button"
                    )

            # =================================================
            # DATA QUALITY REPORT
            # =================================================

            st.divider()
            st.header("🔍 Data Quality Report")

            try:
                quality_report = generate_data_quality_report(df)

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("Quality Summary")

                    # Avoid st.json() here because some agent outputs
                    # may contain values that are not JSON-compatible.
                    if isinstance(quality_report, pd.DataFrame):
                        st.dataframe(
                            quality_report,
                            width="stretch"
                        )
                    elif isinstance(quality_report, dict):
                        st.write(quality_report)
                    elif quality_report is None:
                        st.info("No quality report was returned.")
                    else:
                        st.write(quality_report)

                with col2:
                    st.subheader("Missing Values Per Column")

                    missing_data = df.isnull().sum()

                    missing_df = pd.DataFrame({
                        "Column": missing_data.index,
                        "Missing Values": missing_data.values
                    })

                    st.dataframe(
                        missing_df,
                        width="stretch"
                    )

            except Exception as e:
                logger.exception("An error occurred while processing the request")
                st.error(f"Data quality report failed: {e}")

            # =================================================
            # AUTOMATED DATA CLEANING
            # =================================================

            st.divider()
            st.header("🧹 Automated Data Cleaning")

            remove_duplicate_option = st.checkbox(
                "Remove Duplicate Rows",
                value=True,
                key="remove_duplicates_checkbox"
            )

            handle_missing_option = st.checkbox(
                "Handle Missing Values",
                value=True,
                key="handle_missing_checkbox"
            )

            # The cleaning agent requires a strategy argument.
            # Median is a sensible default for numeric data because it is
            # less affected by extreme values than the mean.
            missing_strategy = st.selectbox(
                "Missing-value handling strategy",
                options=["median", "mean", "mode", "drop"],
                format_func=lambda value: {
                    "median": "Median (recommended for numeric data)",
                    "mean": "Mean",
                    "mode": "Mode (most frequent value)",
                    "drop": "Drop rows containing missing values"
                }[value],
                disabled=not handle_missing_option,
                key="missing_value_strategy"
            )

            if st.button(
                "🚀 Clean My Dataset",
                key="clean_dataset_button"
            ):
                try:
                    cleaned_df = df.copy()

                    if remove_duplicate_option:
                        cleaned_df = remove_duplicates(cleaned_df)

                    if handle_missing_option:
                        cleaned_df = handle_missing_values(
                            cleaned_df,
                            strategy=missing_strategy
                        )

                    if not isinstance(cleaned_df, pd.DataFrame):
                        raise TypeError(
                            "Data cleaning functions must return "
                            "a pandas DataFrame."
                        )

                    st.session_state["cleaned_df"] = cleaned_df.copy()
                    st.success("Dataset cleaned successfully!")
                    if handle_missing_option:
                        st.caption(
                            f"Missing-value strategy applied: {missing_strategy.title()}"
                        )

                except Exception as e:
                    logger.exception("An error occurred while processing the request")
                    st.error(f"Data cleaning failed: {e}")

            # -------------------------------------------------
            # DISPLAY CLEANED DATA
            # -------------------------------------------------

            if st.session_state["cleaned_df"] is not None:
                cleaned_df = st.session_state["cleaned_df"]

                st.subheader("✨ Cleaned Dataset")

                st.dataframe(
                    cleaned_df.head(20),
                    width="stretch"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric("Original Rows", len(df))
                col2.metric("Cleaned Rows", len(cleaned_df))
                col3.metric(
                    "Remaining Missing Values",
                    int(cleaned_df.isnull().sum().sum())
                )

                csv_data = cleaned_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="📥 Download Cleaned CSV",
                    data=csv_data,
                    file_name="cleaned_dataset.csv",
                    mime="text/csv",
                    key="download_cleaned_csv"
                )

            # =================================================
            # OUTLIER DETECTION
            # =================================================

            st.divider()
            st.header("🚨 Outlier Detection")

            try:
                outlier_report = detect_outliers(df)

                # Handle DataFrame, dictionary, Series, and None
                # without evaluating a DataFrame as True/False.
                if isinstance(outlier_report, pd.DataFrame):
                    outlier_df = outlier_report.copy()

                elif isinstance(outlier_report, pd.Series):
                    outlier_df = outlier_report.to_frame()

                elif isinstance(outlier_report, dict):
                    outlier_df = pd.DataFrame.from_dict(
                        outlier_report,
                        orient="index"
                    )

                elif outlier_report is None:
                    outlier_df = pd.DataFrame()

                else:
                    outlier_df = pd.DataFrame(outlier_report)

                if not outlier_df.empty:
                    if outlier_df.index.name is None:
                        outlier_df.index.name = "Column"

                    st.dataframe(
                        outlier_df,
                        width="stretch"
                    )
                else:
                    st.info(
                        "No outliers detected or no numerical "
                        "columns available."
                    )

            except Exception as e:
                logger.exception("An error occurred while processing the request")
                st.error(f"Outlier detection failed: {e}")

            # ============================================================
            # ADVANCED INTERACTIVE DATA VISUALIZATION
            # ============================================================

            st.divider()
            st.header("📊 Advanced Interactive Data Visualization")
            st.caption(
                "Create interactive charts, explore relationships, "
                "and download your visualizations."
            )

            numeric_columns = df.select_dtypes(
                include="number"
            ).columns.tolist()

            categorical_columns = df.select_dtypes(
                include=["object", "category", "bool", "string"]
            ).columns.tolist()

            all_columns = df.columns.tolist()

            chart_type = st.selectbox(
                "Choose a chart type",
                [
                    "Histogram",
                    "Bar Chart",
                    "Line Chart",
                    "Scatter Plot",
                    "Box Plot",
                    "Violin Plot",
                    "Pie Chart",
                    "Correlation Heatmap"
                ],
                key="advanced_chart_type"
            )

            chart_title = st.text_input(
                "Chart title",
                value=f"{chart_type} Analysis",
                key="advanced_chart_title"
            )

            fig = None

            # --------------------------------------------------------
            # HISTOGRAM
            # --------------------------------------------------------
            if chart_type == "Histogram":
                if numeric_columns:
                    selected_column = st.selectbox(
                        "Select a numerical column",
                        numeric_columns,
                        key="advanced_histogram_column"
                    )

                    fig = px.histogram(
                        df,
                        x=selected_column,
                        title=chart_title,
                        template="plotly_white",
                        marginal="box"
                    )
                    fig.update_layout(
                        xaxis_title=selected_column,
                        yaxis_title="Frequency"
                    )
                else:
                    st.warning(
                        "A histogram requires at least one numerical column."
                    )

            # --------------------------------------------------------
            # BAR CHART
            # --------------------------------------------------------
            elif chart_type == "Bar Chart":
                selected_column = st.selectbox(
                    "Select a category column",
                    all_columns,
                    key="advanced_bar_column"
                )
                top_n = st.slider(
                    "Maximum categories to display",
                    min_value=5,
                    max_value=30,
                    value=10,
                    key="advanced_bar_top_n"
                )

                counts = (
                    df[selected_column]
                    .astype("string")
                    .fillna("Missing")
                    .value_counts()
                    .head(top_n)
                    .rename_axis("Category")
                    .reset_index(name="Count")
                )

                fig = px.bar(
                    counts,
                    x="Category",
                    y="Count",
                    color="Count",
                    text_auto=True,
                    title=chart_title,
                    template="plotly_white"
                )
                fig.update_layout(
                    xaxis_title=selected_column,
                    yaxis_title="Number of records"
                )

            # --------------------------------------------------------
            # LINE CHART
            # --------------------------------------------------------
            elif chart_type == "Line Chart":
                if numeric_columns and all_columns:
                    x_column = st.selectbox(
                        "Select the X-axis column",
                        all_columns,
                        key="advanced_line_x"
                    )
                    y_column = st.selectbox(
                        "Select the Y-axis numerical column",
                        numeric_columns,
                        key="advanced_line_y"
                    )

                    line_df = df[[x_column, y_column]].dropna().copy()
                    try:
                        line_df = line_df.sort_values(x_column)
                    except (TypeError, ValueError):
                        pass

                    if not line_df.empty:
                        fig = px.line(
                            line_df,
                            x=x_column,
                            y=y_column,
                            markers=True,
                            title=chart_title,
                            template="plotly_white"
                        )
                    else:
                        st.warning("There are no valid rows for this line chart.")
                else:
                    st.warning(
                        "A line chart requires at least one numerical column."
                    )

            # --------------------------------------------------------
            # SCATTER PLOT
            # --------------------------------------------------------
            elif chart_type == "Scatter Plot":
                if len(numeric_columns) >= 2:
                    scatter_col1, scatter_col2 = st.columns(2)
                    with scatter_col1:
                        x_column = st.selectbox(
                            "Select the X-axis",
                            numeric_columns,
                            key="advanced_scatter_x"
                        )
                    with scatter_col2:
                        default_y_index = 1 if len(numeric_columns) > 1 else 0
                        y_column = st.selectbox(
                            "Select the Y-axis",
                            numeric_columns,
                            index=default_y_index,
                            key="advanced_scatter_y"
                        )

                    color_options = ["No grouping"] + categorical_columns
                    color_column = st.selectbox(
                        "Color points by (optional)",
                        color_options,
                        key="advanced_scatter_color"
                    )

                    scatter_data = df.copy()
                    fig = px.scatter(
                        scatter_data,
                        x=x_column,
                        y=y_column,
                        color=(
                            None if color_column == "No grouping"
                            else color_column
                        ),
                        title=chart_title,
                        template="plotly_white",
                        hover_data=[
                            column for column in all_columns
                            if column not in [x_column, y_column]
                        ]
                    )
                else:
                    st.warning(
                        "A scatter plot requires at least two numerical columns."
                    )

            # --------------------------------------------------------
            # BOX PLOT
            # --------------------------------------------------------
            elif chart_type == "Box Plot":
                if numeric_columns:
                    y_column = st.selectbox(
                        "Select a numerical column",
                        numeric_columns,
                        key="advanced_box_y"
                    )
                    group_options = ["No grouping"] + categorical_columns
                    group_column = st.selectbox(
                        "Group by category (optional)",
                        group_options,
                        key="advanced_box_group"
                    )

                    fig = px.box(
                        df,
                        y=y_column,
                        color=(
                            None if group_column == "No grouping"
                            else group_column
                        ),
                        points="outliers",
                        title=chart_title,
                        template="plotly_white"
                    )
                else:
                    st.warning(
                        "A box plot requires at least one numerical column."
                    )

            # --------------------------------------------------------
            # VIOLIN PLOT
            # --------------------------------------------------------
            elif chart_type == "Violin Plot":
                if numeric_columns:
                    y_column = st.selectbox(
                        "Select a numerical column",
                        numeric_columns,
                        key="advanced_violin_y"
                    )
                    group_options = ["No grouping"] + categorical_columns
                    group_column = st.selectbox(
                        "Group by category (optional)",
                        group_options,
                        key="advanced_violin_group"
                    )

                    fig = px.violin(
                        df,
                        y=y_column,
                        x=(
                            None if group_column == "No grouping"
                            else group_column
                        ),
                        box=True,
                        points="outliers",
                        title=chart_title,
                        template="plotly_white"
                    )
                else:
                    st.warning(
                        "A violin plot requires at least one numerical column."
                    )

            # --------------------------------------------------------
            # PIE CHART
            # --------------------------------------------------------
            elif chart_type == "Pie Chart":
                selected_column = st.selectbox(
                    "Select a category column",
                    all_columns,
                    key="advanced_pie_column"
                )
                pie_counts = (
                    df[selected_column]
                    .astype("string")
                    .fillna("Missing")
                    .value_counts()
                    .rename_axis("Category")
                    .reset_index(name="Count")
                )
                pie_limit = st.slider(
                    "Maximum slices to display",
                    min_value=3,
                    max_value=20,
                    value=min(8, max(3, len(pie_counts))),
                    key="advanced_pie_limit"
                )
                if len(pie_counts) > pie_limit:
                    visible_pie = pie_counts.head(pie_limit - 1).copy()
                    other_count = pie_counts.iloc[pie_limit - 1:]["Count"].sum()
                    visible_pie = pd.concat(
                        [
                            visible_pie,
                            pd.DataFrame(
                                [{"Category": "Other", "Count": other_count}]
                            )
                        ],
                        ignore_index=True
                    )
                else:
                    visible_pie = pie_counts

                fig = px.pie(
                    visible_pie,
                    names="Category",
                    values="Count",
                    hole=0.35,
                    title=chart_title,
                    template="plotly_white"
                )
                fig.update_traces(
                    textposition="inside",
                    textinfo="percent+label",
                    hovertemplate="%{label}<br>Count: %{value}<br>Share: %{percent}<extra></extra>"
                )

            # --------------------------------------------------------
            # CORRELATION HEATMAP
            # --------------------------------------------------------
            elif chart_type == "Correlation Heatmap":
                if len(numeric_columns) >= 2:
                    correlation = df[numeric_columns].corr()
                    fig = px.imshow(
                        correlation,
                        text_auto=".2f",
                        color_continuous_scale="RdBu_r",
                        zmin=-1,
                        zmax=1,
                        aspect="auto",
                        title=chart_title,
                        template="plotly_white"
                    )
                else:
                    st.warning(
                        "A correlation heatmap requires at least two numerical columns."
                    )

            # --------------------------------------------------------
            # DISPLAY AND DOWNLOAD CHART
            # --------------------------------------------------------
            if fig is not None:
                fig.update_layout(
                    height=550,
                    title_x=0.5,
                    hovermode="closest",
                    margin=dict(l=30, r=30, t=75, b=45)
                )

                st.plotly_chart(
                    fig,
                    width="stretch",
                    config={
                        "displayModeBar": True,
                        "scrollZoom": True,
                        "displaylogo": False
                    }
                )

                with st.expander("📥 Export this chart"):
                    st.download_button(
                        "Download chart data as CSV",
                        data=(
                            df.to_csv(index=False).encode("utf-8")
                        ),
                        file_name="visualization_data.csv",
                        mime="text/csv",
                        key="download_visualization_data"
                    )
                    st.caption(
                        "Use the Plotly chart toolbar to save the chart as an image. "
                        "This avoids requiring an additional image-export package."
                    )

            # =================================================
            # STEP 17: AUTOMATED DATA ANALYSIS AGENT
            # =================================================

            st.divider()
            st.header("⚡ Automated Data Analysis")
            st.caption(
                "Automatically profile the dataset, calculate statistics, "
                "identify patterns and generate data-driven findings."
            )

            if generate_complete_analysis is None:
                st.warning(
                    "The automated analysis agent could not be imported. "
                    "Check that agents/automated_analysis.py exists and "
                    "contains generate_complete_analysis(df)."
                )
            else:
                if st.button(
                    "🚀 Run Complete Automated Analysis",
                    key="run_automated_analysis_button"
                ):
                    with st.spinner("Analyzing dataset structure, statistics and patterns..."):
                        try:
                            automated_result = generate_complete_analysis(df)
                            st.session_state["automated_analysis_result"] = automated_result
                        except Exception as e:
                            logger.exception("An error occurred while processing the request")
                            st.session_state["automated_analysis_result"] = {
                                "success": False,
                                "error": str(e)
                            }

                automated_result = st.session_state.get("automated_analysis_result")
                if automated_result is not None:
                    if isinstance(automated_result, dict):
                        if automated_result.get("success") is False or automated_result.get("error"):
                            st.error(str(automated_result.get("error", "Automated analysis failed.")))
                        else:
                            st.success("Automated dataset analysis completed.")
                            for section_name, section_value in automated_result.items():
                                if section_name in {"success", "error"}:
                                    continue
                                with st.expander(str(section_name).replace("_", " ").title(), expanded=True):
                                    if isinstance(section_value, pd.DataFrame):
                                        st.dataframe(section_value, width="stretch")
                                    elif isinstance(section_value, pd.Series):
                                        st.dataframe(section_value.to_frame(), width="stretch")
                                    elif isinstance(section_value, (dict, list, tuple)):
                                        st.write(section_value)
                                    else:
                                        st.write(str(section_value))
                    elif isinstance(automated_result, pd.DataFrame):
                        st.success("Automated analysis completed.")
                        st.dataframe(automated_result, width="stretch")
                    else:
                        st.success("Automated analysis completed.")
                        st.write(automated_result)

            # =================================================
            # STEP 17: AI ANOMALY DETECTION
            # =================================================

            st.divider()
            st.header("🚨 AI Anomaly Detection")
            st.caption(
                "Find unusual records in numerical data. Anomalies are "
                "statistical flags for investigation, not proof of errors."
            )

            numeric_anomaly_columns = df.select_dtypes(include="number").columns.tolist()
            if not numeric_anomaly_columns:
                st.info("Anomaly detection requires at least one numerical column.")
            elif generate_anomaly_analysis is None:
                st.warning(
                    "The anomaly detection agent could not be imported. "
                    "Check that agents/anomaly_detection.py exists and "
                    "contains generate_anomaly_analysis(df, contamination=...)."
                )
            else:
                contamination = st.slider(
                    "Expected proportion of anomalies",
                    min_value=0.01,
                    max_value=0.20,
                    value=0.05,
                    step=0.01,
                    help="This is a model setting, not a known anomaly rate.",
                    key="anomaly_contamination"
                )

                if st.button("🔎 Detect Anomalies", key="run_anomaly_detection_button"):
                    with st.spinner("Scanning numerical records for unusual patterns..."):
                        try:
                            anomaly_result = generate_anomaly_analysis(
                                df,
                                contamination=contamination
                            )
                            st.session_state["anomaly_analysis_result"] = anomaly_result
                        except Exception as e:
                            logger.exception("An error occurred while processing the request")
                            st.session_state["anomaly_analysis_result"] = {
                                "success": False,
                                "error": str(e)
                            }

                anomaly_result = st.session_state.get("anomaly_analysis_result")
                if anomaly_result is not None:
                    if isinstance(anomaly_result, dict):
                        if anomaly_result.get("success") is False or anomaly_result.get("error"):
                            st.error(str(anomaly_result.get("error", "Anomaly detection failed.")))
                        else:
                            anomaly_table = None
                            for candidate_key in (
                                "anomalies", "anomaly_df", "anomaly_data",
                                "anomaly_records", "results", "data"
                            ):
                                candidate = anomaly_result.get(candidate_key)
                                if isinstance(candidate, pd.DataFrame):
                                    anomaly_table = candidate
                                    break
                                if isinstance(candidate, (list, tuple)):
                                    try:
                                        anomaly_table = pd.DataFrame(candidate)
                                        break
                                    except Exception:
                                        logger.exception("An error occurred while processing the request")
                                        pass

                            anomaly_count = anomaly_result.get(
                                "anomaly_count",
                                anomaly_result.get("total_anomalies")
                            )
                            if anomaly_count is None and anomaly_table is not None:
                                anomaly_count = len(anomaly_table)

                            if anomaly_count is not None:
                                metric_col1, metric_col2 = st.columns(2)
                                metric_col1.metric("Detected Anomalies", f"{int(anomaly_count):,}")
                                metric_col2.metric(
                                    "Anomaly Rate",
                                    f"{(float(anomaly_count) / len(df) * 100):.2f}%" if len(df) else "N/A"
                                )

                            if anomaly_table is not None:
                                st.subheader("Unusual Records")
                                st.dataframe(anomaly_table, width="stretch")
                                st.download_button(
                                    "📥 Download Anomaly Records",
                                    data=anomaly_table.to_csv(index=False).encode("utf-8"),
                                    file_name="detected_anomalies.csv",
                                    mime="text/csv",
                                    key="download_anomaly_records"
                                )

                            st.subheader("Detection Details")
                            for result_key, result_value in anomaly_result.items():
                                if result_key in {"anomalies", "anomaly_df", "anomaly_data", "anomaly_records", "results", "data"}:
                                    continue
                                if isinstance(result_value, pd.DataFrame):
                                    st.dataframe(result_value, width="stretch")
                                else:
                                    st.write(f"**{str(result_key).replace('_', ' ').title()}:** {result_value}")
                    elif isinstance(anomaly_result, pd.DataFrame):
                        st.dataframe(anomaly_result, width="stretch")
                        st.download_button(
                            "📥 Download Anomaly Records",
                            data=anomaly_result.to_csv(index=False).encode("utf-8"),
                            file_name="detected_anomalies.csv",
                            mime="text/csv",
                            key="download_anomaly_records_dataframe"
                        )
                    else:
                        st.write(anomaly_result)

            # =================================================
            # STEP 17: OLLAMA AI BUSINESS ANALYSIS
            # =================================================

            st.divider()
            st.header("🦙 Ollama AI-Powered Dataset Report")
            st.caption(
                "Generate a natural-language business report locally using "
                "your configured Ollama model (qwen2.5:3b)."
            )

            if ask_ollama is None:
                st.warning(
                    "Ollama integration could not be imported. Check that "
                    "agents/llm_provider.py contains ask_ollama(prompt), "
                    "and that Ollama is running with qwen2.5:3b installed."
                )
            else:
                if st.button(
                    "🧠 Generate Full AI Analysis Report",
                    key="generate_ollama_report_button"
                ):
                    try:
                        numeric_summary = df.describe(include="all").fillna("").to_string()
                        missing_summary = df.isnull().sum().to_string()
                        sample_data = df.head(8).to_string(index=False)
                        prompt = f"""
You are a senior data analyst and business intelligence consultant.
Analyze the dataset information below and write a useful, evidence-based report.

Required report sections:
1. Executive summary
2. Important findings and trends
3. Numerical column analysis
4. Categorical column analysis
5. Data quality issues (missing values and duplicates)
6. Relationships or patterns that can be supported by the sample/statistics
7. Business opportunities and risks
8. Five practical, prioritized recommendations
9. Conclusion

Rules:
- Use only facts supported by the supplied statistics and sample.
- Do not invent revenue, dates, trends, correlations or business facts.
- Clearly label assumptions and mention when the dataset lacks enough information.
- Keep the report structured with headings and concise explanations.

Dataset dimensions: {df.shape[0]} rows x {df.shape[1]} columns
Column names: {df.columns.tolist()}
Data types:
{df.dtypes.astype(str).to_string()}
Descriptive statistics:
{numeric_summary[:10000]}
Missing values by column:
{missing_summary[:5000]}
Sample rows:
{sample_data[:8000]}
"""
                        with st.spinner("Ollama is preparing your detailed analysis report..."):
                            ollama_result = ask_ollama(prompt)
                        if isinstance(ollama_result, dict):
                            ollama_text = ollama_result.get(
                                "response",
                                ollama_result.get("content", str(ollama_result))
                            )
                        else:
                            ollama_text = str(ollama_result)
                        st.session_state["ollama_analysis_result"] = ollama_text
                    except Exception as e:
                        logger.exception("An error occurred while processing the request")
                        st.error(
                            f"Ollama analysis failed: {e}. Confirm that Ollama is running "
                            "and qwen2.5:3b is available (ollama list)."
                        )

                if st.session_state.get("ollama_analysis_result"):
                    st.markdown(st.session_state["ollama_analysis_result"])
                    st.download_button(
                        "📥 Download Ollama AI Report",
                        data=st.session_state["ollama_analysis_result"].encode("utf-8"),
                        file_name="ollama_ai_analysis_report.md",
                        mime="text/markdown",
                        key="download_ollama_report"
                    )

            # =================================================
            # STEP 18: ADVANCED AI BUSINESS INTELLIGENCE & DECISION SUPPORT
            # =================================================

            st.divider()
            st.header("🏢 AI Business Intelligence & Decision Support")
            st.caption(
                "Combine business KPIs, performance analysis, risk detection, "
                "opportunity identification and Ollama-powered strategy."
            )

            step18_agents = {
                "Decision support": analyze_business_performance,
                "Performance analysis": analyze_business_performance_details,
                "Risk and opportunity detection": detect_business_risks_and_opportunities,
                "Strategic recommendations": generate_strategic_recommendations
            }
            unavailable_agents = [name for name, agent in step18_agents.items() if agent is None]

            if unavailable_agents:
                st.warning(
                    "Some Step 18 agent modules could not be imported: "
                    + ", ".join(unavailable_agents)
                    + ". Check that the matching Python files exist in the agents folder "
                    "and that their function names match the Step 18 instructions."
                )

            if st.button(
                "📊 Run Business Intelligence Analysis",
                key="run_step18_business_analysis"
            ):
                with st.spinner("Calculating business KPIs, performance, risks and opportunities..."):
                    try:
                        if analyze_business_performance is not None:
                            st.session_state["decision_support_result"] = analyze_business_performance(df)
                        if analyze_business_performance_details is not None:
                            st.session_state["business_performance_result"] = analyze_business_performance_details(df)
                        if detect_business_risks_and_opportunities is not None:
                            st.session_state["business_risk_result"] = detect_business_risks_and_opportunities(df)
                    except Exception as e:
                        logger.exception("An error occurred while processing the request")
                        st.error(f"Business intelligence analysis failed: {e}")

            decision_result = st.session_state.get("decision_support_result")
            performance_result = st.session_state.get("business_performance_result")
            risk_result = st.session_state.get("business_risk_result")

            if isinstance(decision_result, dict):
                if decision_result.get("status") == "error":
                    st.error(decision_result.get("message", "Decision support analysis failed."))
                else:
                    st.subheader("📌 Business KPI Summary")
                    kpis = decision_result.get("kpis", {})
                    if kpis:
                        kpi_items = list(kpis.items())
                        for start in range(0, len(kpi_items), 4):
                            metric_columns = st.columns(min(4, len(kpi_items) - start))
                            for metric_column, (metric_name, metric_value) in zip(
                                metric_columns, kpi_items[start:start + 4]
                            ):
                                if isinstance(metric_value, (int, float)):
                                    metric_column.metric(metric_name, f"{metric_value:,.2f}" if isinstance(metric_value, float) else f"{metric_value:,}")
                                else:
                                    metric_column.metric(metric_name, str(metric_value))

                    with st.expander("⚠️ Initial business risk checks", expanded=True):
                        for item in decision_result.get("risks", []):
                            st.write(f"• {item}")
                    with st.expander("💡 Business opportunities", expanded=True):
                        for item in decision_result.get("opportunities", []):
                            st.write(f"• {item}")
                    with st.expander("🎯 Initial strategic recommendations", expanded=True):
                        for item in decision_result.get("recommendations", []):
                            st.write(f"• {item}")

            if isinstance(performance_result, dict):
                if performance_result.get("status") == "error":
                    st.error(performance_result.get("message", "Performance analysis failed."))
                else:
                    with st.expander("📈 Detailed business performance", expanded=True):
                        for section_name in (
                            "summary", "revenue_analysis", "profit_analysis",
                            "category_analysis", "monthly_analysis", "detected_columns"
                        ):
                            section_value = performance_result.get(section_name)
                            if section_value:
                                st.markdown(f"**{section_name.replace('_', ' ').title()}**")
                                st.write(section_value)
                        insights_list = performance_result.get("insights", [])
                        if insights_list:
                            st.markdown("**Data-derived performance insights**")
                            for insight in insights_list:
                                st.write(f"• {insight}")

            if isinstance(risk_result, dict):
                if risk_result.get("status") == "error":
                    st.error(risk_result.get("message", "Risk analysis failed."))
                else:
                    risk_col, opportunity_col = st.columns(2)
                    risk_col.metric("Detected Risk Items", risk_result.get("risk_count", 0))
                    opportunity_col.metric("Opportunity Items", risk_result.get("opportunity_count", 0))
                    with st.expander("🚨 Risk details", expanded=True):
                        risk_details = risk_result.get("risk_details", [])
                        if risk_details:
                            st.dataframe(pd.DataFrame(risk_details), width="stretch")
                        else:
                            st.info("No specific risk items were flagged by the available checks.")
                    with st.expander("🚀 Opportunity details", expanded=True):
                        opportunity_details = risk_result.get("opportunity_details", [])
                        if opportunity_details:
                            st.dataframe(pd.DataFrame(opportunity_details), width="stretch")
                        else:
                            st.info("No specific opportunities were identified from the available columns.")

            # Ollama is called only when the user explicitly requests the strategic report.
            if generate_strategic_recommendations is None:
                st.info("Create agents/strategic_recommendations.py to enable Ollama strategic recommendations.")
            elif not isinstance(performance_result, dict) or not isinstance(risk_result, dict):
                st.info("Run Business Intelligence Analysis first. Then generate the strategic report.")
            else:
                if st.button(
                    "🦙 Generate AI Strategic Business Report",
                    key="generate_step18_strategic_report"
                ):
                    with st.spinner("Ollama is preparing strategic business recommendations..."):
                        try:
                            strategic_result = generate_strategic_recommendations(
                                performance_result,
                                risk_result,
                                decision_data=decision_result
                            )
                            st.session_state["strategic_recommendations_result"] = strategic_result
                        except Exception as e:
                            logger.exception("An error occurred while processing the request")
                            st.session_state["strategic_recommendations_result"] = {
                                "status": "error",
                                "message": str(e)
                            }

            strategic_result = st.session_state.get("strategic_recommendations_result")
            if isinstance(strategic_result, dict):
                if strategic_result.get("status") == "error":
                    st.error(strategic_result.get("message", "Strategic report generation failed."))
                elif strategic_result.get("recommendations"):
                    st.subheader("🧠 AI Strategic Business Report")
                    report_text = str(strategic_result["recommendations"])
                    st.markdown(report_text)
                    st.caption(f"Generated locally using Ollama model: {strategic_result.get('model', 'configured model')}")
                    st.download_button(
                        "📥 Download Strategic Business Report",
                        data=report_text.encode("utf-8"),
                        file_name="AI_Strategic_Business_Report.md",
                        mime="text/markdown",
                        key="download_step18_strategic_report"
                    )

            # =================================================
            # STEP 19: AI BUSINESS FORECASTING & OPTIMIZATION AGENTS
            # =================================================

            st.divider()
            st.header("🚀 AI Business Forecasting & Optimization")
            st.caption(
                "Run revenue forecasting, what-if scenarios, profit analysis, "
                "demand and inventory planning, and Ollama business advice."
            )

            numeric_business_columns = df.select_dtypes(include="number").columns.tolist()
            all_business_columns = df.columns.tolist()
            detected_business = (
                detect_business_columns(df)
                if detect_business_columns is not None
                else {"date_column": None, "revenue_column": None}
            )

            # 19.1 Business revenue forecasting
            with st.expander("📈 1. Business Revenue Forecasting", expanded=False):
                if business_revenue_forecast is None:
                    st.warning("business_forecasting.py could not be imported. Check the file and its dependencies.")
                elif not numeric_business_columns or not all_business_columns:
                    st.info("Upload a dataset with date and numeric revenue columns to use forecasting.")
                else:
                    date_default = detected_business.get("date_column")
                    revenue_default = detected_business.get("revenue_column")
                    date_index = all_business_columns.index(date_default) if date_default in all_business_columns else 0
                    revenue_index = numeric_business_columns.index(revenue_default) if revenue_default in numeric_business_columns else 0
                    fc1, fc2, fc3 = st.columns(3)
                    with fc1:
                        forecast_date_col = st.selectbox("Date column", all_business_columns, index=date_index, key="step19_forecast_date")
                    with fc2:
                        forecast_revenue_col = st.selectbox("Revenue column", numeric_business_columns, index=revenue_index, key="step19_forecast_revenue")
                    with fc3:
                        forecast_periods = st.number_input("Periods to forecast", min_value=1, max_value=365, value=30, step=1, key="step19_forecast_periods")
                    fc4, fc5 = st.columns(2)
                    with fc4:
                        forecast_frequency = st.selectbox("Forecast frequency", ["D", "W", "MS"], format_func=lambda x: {"D":"Daily", "W":"Weekly", "MS":"Monthly"}[x], key="step19_forecast_frequency")
                    with fc5:
                        forecast_model = st.selectbox("Forecast model", ["linear", "random_forest"], key="step19_forecast_model")
                    if st.button("Run Business Forecast", key="step19_run_forecast"):
                        try:
                            with st.spinner("Building business revenue forecast..."):
                                st.session_state["business_forecast_result"] = business_revenue_forecast(
                                    df, forecast_date_col, forecast_revenue_col,
                                    periods=int(forecast_periods), frequency=forecast_frequency,
                                    model_type=forecast_model
                                )
                            st.success("Business forecast completed.")
                        except Exception as e:
                            logger.exception("An error occurred while processing the request")
                            st.error(f"Business forecasting failed: {e}")
                    forecast_result = st.session_state.get("business_forecast_result")
                    if isinstance(forecast_result, dict):
                        metrics = forecast_result.get("metrics", {})
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Historical Revenue", f"{metrics.get('historical_revenue', 0):,.2f}")
                        m2.metric("Forecast Revenue", f"{metrics.get('forecast_revenue', 0):,.2f}")
                        m3.metric("Average Forecast", f"{metrics.get('average_forecast', 0):,.2f}")
                        hist_df = forecast_result.get("historical")
                        future_df = forecast_result.get("forecast")
                        if isinstance(hist_df, pd.DataFrame) and not hist_df.empty:
                            st.markdown("**Historical revenue**")
                            st.dataframe(hist_df, width="stretch")
                        if isinstance(future_df, pd.DataFrame) and not future_df.empty:
                            st.markdown("**Forecast results**")
                            st.dataframe(future_df, width="stretch")
                            forecast_chart = px.line(future_df, x="Date", y="Forecast", title="Business Revenue Forecast", markers=True, template="plotly_white")
                            st.plotly_chart(forecast_chart, width="stretch")
                            st.download_button("Download Forecast CSV", future_df.to_csv(index=False).encode("utf-8"), "business_revenue_forecast.csv", "text/csv", key="download_step19_forecast")
                        for insight in forecast_result.get("insights", []):
                            st.write(f"• {insight}")

            # 19.2 What-if scenario analysis
            with st.expander("🧪 2. What-if Scenario Analysis", expanded=False):
                if run_what_if_analysis is None:
                    st.warning("scenario_analysis.py could not be imported.")
                elif not numeric_business_columns:
                    st.info("A numeric revenue column is required.")
                else:
                    revenue_candidates = [c for c in numeric_business_columns if any(k in str(c).lower() for k in ("revenue", "sales", "amount"))]
                    cost_candidates = [c for c in numeric_business_columns if any(k in str(c).lower() for k in ("cost", "expense"))]
                    scenario_rev_default = revenue_candidates[0] if revenue_candidates else numeric_business_columns[0]
                    scenario_revenue_col = st.selectbox("Scenario revenue column", numeric_business_columns, index=numeric_business_columns.index(scenario_rev_default), key="step19_scenario_revenue")
                    scenario_cost_options = ["No cost column"] + numeric_business_columns
                    scenario_cost_default = cost_candidates[0] if cost_candidates else "No cost column"
                    scenario_cost_col = st.selectbox("Cost column (optional)", scenario_cost_options, index=scenario_cost_options.index(scenario_cost_default), key="step19_scenario_cost")
                    sc1, sc2, sc3 = st.columns(3)
                    with sc1:
                        price_change = st.slider("Price change (%)", -50, 100, 0, key="step19_price_change")
                    with sc2:
                        quantity_change = st.slider("Quantity change (%)", -50, 200, 0, key="step19_quantity_change")
                    with sc3:
                        cost_change = st.slider("Cost change (%)", -50, 100, 0, key="step19_cost_change")
                    if st.button("Run What-if Scenario", key="step19_run_scenario"):
                        try:
                            st.session_state["scenario_analysis_result"] = run_what_if_analysis(
                                df, revenue_column=scenario_revenue_col,
                                cost_column=None if scenario_cost_col == "No cost column" else scenario_cost_col,
                                price_change_pct=price_change,
                                quantity_change_pct=quantity_change,
                                cost_change_pct=cost_change
                            )
                            st.success("Scenario analysis completed.")
                        except Exception as e:
                            logger.exception("An error occurred while processing the request")
                            st.error(f"Scenario analysis failed: {e}")
                    scenario_result = st.session_state.get("scenario_analysis_result")
                    if isinstance(scenario_result, dict):
                        st.dataframe(scenario_result.get("results", pd.DataFrame()), width="stretch")
                        if scenario_result.get("has_cost_data"):
                            st.metric("Scenario Profit Change", f"{scenario_result.get('profit_change', 0):,.2f}")
                        else:
                            st.info("Add a cost column to calculate scenario profit. Revenue scenario is still available.")

            # 19.3 Profit optimization
            with st.expander("💰 3. Profit Optimization", expanded=False):
                if run_profit_optimization is None:
                    st.warning("profit_optimization.py could not be imported.")
                elif not numeric_business_columns:
                    st.info("A numeric revenue column is required.")
                else:
                    rev_options = [c for c in numeric_business_columns if any(k in str(c).lower() for k in ("revenue", "sales", "amount"))]
                    cost_options = ["No cost column"] + [c for c in numeric_business_columns if any(k in str(c).lower() for k in ("cost", "expense"))]
                    product_options = ["No product column"] + all_business_columns
                    qty_options = ["No quantity column"] + numeric_business_columns
                    rev_default = rev_options[0] if rev_options else numeric_business_columns[0]
                    cost_default = cost_options[1] if len(cost_options) > 1 else "No cost column"
                    product_default = next((c for c in all_business_columns if any(k in str(c).lower() for k in ("product", "item", "sku"))), "No product column")
                    qty_default = next((c for c in numeric_business_columns if any(k in str(c).lower() for k in ("quantity", "units", "qty"))), "No quantity column")
                    pc1, pc2 = st.columns(2)
                    with pc1:
                        profit_revenue_col = st.selectbox("Revenue column", numeric_business_columns, index=numeric_business_columns.index(rev_default), key="step19_profit_revenue")
                        profit_cost_col = st.selectbox("Cost column", cost_options, index=cost_options.index(cost_default), key="step19_profit_cost")
                    with pc2:
                        profit_product_col = st.selectbox("Product column", product_options, index=product_options.index(product_default), key="step19_profit_product")
                        profit_qty_col = st.selectbox("Quantity column", qty_options, index=qty_options.index(qty_default), key="step19_profit_quantity")
                    if st.button("Analyze Profitability", key="step19_run_profit"):
                        try:
                            st.session_state["profit_optimization_result"] = run_profit_optimization(
                                df, revenue_column=profit_revenue_col,
                                cost_column=None if profit_cost_col == "No cost column" else profit_cost_col,
                                product_column=None if profit_product_col == "No product column" else profit_product_col,
                                quantity_column=None if profit_qty_col == "No quantity column" else profit_qty_col
                            )
                            st.success("Profitability analysis completed.")
                        except Exception as e:
                            logger.exception("An error occurred while processing the request")
                            st.error(f"Profit optimization failed: {e}")
                    profit_result = st.session_state.get("profit_optimization_result")
                    if isinstance(profit_result, dict):
                        summary = profit_result.get("summary", {})
                        p1, p2, p3 = st.columns(3)
                        p1.metric("Total Revenue", f"{summary.get('total_revenue', 0):,.2f}")
                        p2.metric("Total Cost", "Not supplied" if summary.get("total_cost") is None else f"{summary.get('total_cost'):,.2f}")
                        p3.metric("Profit Margin", "Not available" if summary.get("profit_margin_pct") is None else f"{summary.get('profit_margin_pct'):.2f}%")
                        product_result = profit_result.get("product_analysis")
                        if isinstance(product_result, pd.DataFrame) and not product_result.empty:
                            st.dataframe(product_result, width="stretch")
                            st.download_button("Download Product Profitability CSV", product_result.to_csv(index=False).encode("utf-8"), "product_profitability.csv", "text/csv", key="download_step19_profit")
                        for recommendation in profit_result.get("recommendations", []):
                            st.write(f"• {recommendation}")

            # 19.4 Demand, sales and inventory optimization
            with st.expander("📦 4. Demand, Sales & Inventory Optimization", expanded=False):
                if run_demand_sales_optimization is None:
                    st.warning("demand_sales_optimization.py could not be imported.")
                else:
                    product_guess = next((c for c in all_business_columns if any(k in str(c).lower() for k in ("product", "item", "sku"))), None)
                    quantity_guess = next((c for c in numeric_business_columns if any(k in str(c).lower() for k in ("quantity", "units", "qty"))), None)
                    date_guess = detected_business.get("date_column")
                    if not all_business_columns or not numeric_business_columns:
                        st.info("Demand analysis requires product and numeric quantity columns.")
                    else:
                        product_default_index = all_business_columns.index(product_guess) if product_guess in all_business_columns else 0
                        qty_default_index = numeric_business_columns.index(quantity_guess) if quantity_guess in numeric_business_columns else 0
                        date_options = ["No date column"] + all_business_columns
                        date_default_value = date_guess if date_guess in all_business_columns else "No date column"
                        d1, d2 = st.columns(2)
                        with d1:
                            demand_product_col = st.selectbox("Product / item column", all_business_columns, index=product_default_index, key="step19_demand_product")
                            demand_quantity_col = st.selectbox("Quantity / units sold column", numeric_business_columns, index=qty_default_index, key="step19_demand_quantity")
                        with d2:
                            demand_date_col = st.selectbox("Date column (optional)", date_options, index=date_options.index(date_default_value), key="step19_demand_date")
                            lead_days = st.number_input("Supplier lead time (days)", min_value=0, max_value=365, value=7, key="step19_lead_days")
                        review_days = st.number_input("Review-period buffer (days)", min_value=1, max_value=90, value=7, key="step19_review_days")
                        if st.button("Run Demand & Inventory Analysis", key="step19_run_demand"):
                            try:
                                st.session_state["demand_sales_optimization_result"] = run_demand_sales_optimization(
                                    df, product_column=demand_product_col,
                                    quantity_column=demand_quantity_col,
                                    revenue_column=detected_business.get("revenue_column"),
                                    date_column=None if demand_date_col == "No date column" else demand_date_col,
                                    lead_time_days=int(lead_days), review_period_days=int(review_days)
                                )
                                st.success("Demand and inventory analysis completed.")
                            except Exception as e:
                                logger.exception("An error occurred while processing the request")
                                st.error(f"Demand and inventory analysis failed: {e}")
                        demand_result = st.session_state.get("demand_sales_optimization_result")
                        if isinstance(demand_result, dict):
                            st.write(demand_result.get("summary", {}))
                            st.subheader("Product Demand Analysis")
                            st.dataframe(demand_result.get("product_analysis", pd.DataFrame()), width="stretch")
                            st.subheader("Inventory Planning / Reorder Points")
                            st.dataframe(demand_result.get("inventory_analysis", pd.DataFrame()), width="stretch")
                            trend_df = demand_result.get("sales_trend")
                            if isinstance(trend_df, pd.DataFrame) and not trend_df.empty:
                                st.line_chart(trend_df.set_index("Month")[["Units_Sold"]])
                            for recommendation in demand_result.get("recommendations", []):
                                st.write(f"• {recommendation}")

            # 19.5 AI Business Advisor (Ollama)
            with st.expander("🧠 5. AI Business Advisor (Ollama)", expanded=False):
                if generate_business_advice is None:
                    st.warning("ai_business_advisor.py could not be imported. Check Ollama and the agent file.")
                else:
                    advisor_question = st.text_area(
                        "Ask your AI Business Advisor",
                        value="Review my business performance and give me the top 5 practical recommendations.",
                        key="step19_advisor_question"
                    )
                    if st.button("Generate AI Business Advice", key="step19_run_advisor"):
                        evidence = {
                            "business_intelligence": st.session_state.get("decision_support_result"),
                            "business_performance": st.session_state.get("business_performance_result"),
                            "business_risks": st.session_state.get("business_risk_result"),
                            "business_forecast": st.session_state.get("business_forecast_result"),
                            "scenario_analysis": st.session_state.get("scenario_analysis_result"),
                            "profit_optimization": st.session_state.get("profit_optimization_result"),
                            "demand_sales_optimization": st.session_state.get("demand_sales_optimization_result"),
                        }
                        # Include a compact dataset profile when prior analyses have not been run.
                        evidence["dataset_profile"] = {
                            "rows": int(len(df)),
                            "columns": [str(c) for c in df.columns],
                            "numeric_summary": df.describe(include="all").replace({float("nan"): None}).to_dict()
                        }
                        with st.spinner("Ollama is preparing evidence-based business advice..."):
                            try:
                                st.session_state["ai_business_advice_result"] = generate_business_advice(
                                    evidence, question=advisor_question
                                )
                            except Exception as e:
                                logger.exception("An error occurred while processing the request")
                                st.session_state["ai_business_advice_result"] = {"success": False, "advice": str(e)}
                    advisor_result = st.session_state.get("ai_business_advice_result")
                    if isinstance(advisor_result, dict):
                        if advisor_result.get("success"):
                            st.markdown(advisor_result.get("advice", "No advice returned."))
                        else:
                            st.warning(advisor_result.get("advice", "AI advisor could not generate advice."))
                        st.caption(f"Model: {advisor_result.get('model', 'Ollama')}")
                        advice_text = str(advisor_result.get("advice", ""))
                        if advice_text:
                            st.download_button("Download AI Business Advice", advice_text.encode("utf-8"), "ai_business_advice.md", "text/markdown", key="download_step19_advice")

            # =================================================
            # BUSINESS RECOMMENDATIONS
            # =================================================

            st.divider()
            st.header("💼 AI Business Recommendations")

            st.write(
                "Get AI-powered business strategies, "
                "growth opportunities and decision support."
            )

            if st.button(
                "Generate Business Recommendations",
                key="business_recommendations_button"
            ):
                with st.spinner(
                    "AI is analyzing your business data..."
                ):
                    try:
                        recommendations = (
                            generate_business_recommendations(df)
                        )

                        st.session_state[
                            "business_recommendations"
                        ] = recommendations

                    except Exception as e:
                        logger.exception("An error occurred while processing the request")
                        st.error(
                            f"Recommendation generation failed: {e}"
                        )

            if (
                st.session_state["business_recommendations"]
                is not None
            ):
                st.subheader(
                    "Business Analysis & Recommendations"
                )

                st.markdown(
                    str(st.session_state["business_recommendations"])
                )

            # =================================================
            # PREDICTIVE ANALYTICS
            # =================================================

            st.divider()
            st.header("🤖 AI Predictive Analytics")

            st.write(
                "Analyze your dataset using machine learning "
                "and predict business outcomes."
            )

            try:
                predictive_df, revenue_column = prepare_revenue_data(df)

                if not isinstance(predictive_df, pd.DataFrame):
                    raise TypeError(
                        "prepare_revenue_data() must return a DataFrame "
                        "as its first result."
                    )

                st.subheader("Dataset Overview")

                col1, col2, col3 = st.columns(3)

                col1.metric("Total Records", len(predictive_df))
                col2.metric("Total Features", len(predictive_df.columns))
                col3.metric(
                    "Prediction Methods",
                    "Classification + Regression"
                )

                with st.expander(
                    "View all dataset columns and data types"
                ):
                    column_details = pd.DataFrame({
                        "Column": predictive_df.columns,
                        "Data Type": predictive_df.dtypes.astype(str).values,
                        "Missing Values": predictive_df.isnull().sum().values,
                        "Unique Values": predictive_df.nunique().values
                    })

                    st.dataframe(
                        column_details,
                        width="stretch"
                    )

                # ---------------------------------------------
                # REVENUE ANALYSIS
                # ---------------------------------------------

                st.subheader("💰 Revenue Analysis")

                if revenue_column is not None:
                    revenue_values = pd.to_numeric(
                        predictive_df[revenue_column],
                        errors="coerce"
                    )

                    total_revenue = revenue_values.sum()

                    st.metric(
                        "Total Revenue",
                        f"{total_revenue:,.2f}"
                    )

                    if revenue_column == "Estimated_Revenue":
                        st.info(
                            "Revenue is estimated using Price × Quantity. "
                            "It is not an independently recorded "
                            "revenue figure."
                        )

                    st.write(f"Revenue Column: {revenue_column}")

                    revenue_valid = revenue_values.dropna()

                    if not revenue_valid.empty:
                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Average Revenue Per Record",
                            f"{revenue_valid.mean():,.2f}"
                        )
                        col2.metric(
                            "Highest Recorded Revenue",
                            f"{revenue_valid.max():,.2f}"
                        )
                        col3.metric(
                            "Lowest Recorded Revenue",
                            f"{revenue_valid.min():,.2f}"
                        )

                else:
                    st.warning(
                        "Revenue data not found. Add a Revenue column "
                        "or Price and Quantity columns to enable "
                        "revenue analysis."
                    )

                # ---------------------------------------------
                # TARGET SELECTION
                # ---------------------------------------------

                st.subheader("🎯 Prediction Target Selection")

                eligible_targets = [
                    col for col in predictive_df.columns
                    if predictive_df[col].nunique(dropna=True) > 1
                    and predictive_df[col].notna().sum() >= 10
                ]

                if eligible_targets:
                    default_index = (
                        eligible_targets.index(revenue_column)
                        if revenue_column in eligible_targets
                        else 0
                    )

                    target_column = st.selectbox(
                        "Select the column you want to predict:",
                        eligible_targets,
                        index=default_index,
                        key="predictive_target"
                    )

                    st.info(
                        f"Selected prediction target: {target_column}"
                    )

                    if st.button(
                        "🚀 Run AI Predictive Analysis",
                        key="run_predictive_analysis"
                    ):
                        with st.spinner(
                            "Training machine learning model..."
                        ):
                            try:
                                result = run_predictive_analysis(
                                    predictive_df,
                                    target_column
                                )
                                st.session_state[
                                    "predictive_result"
                                ] = result
                            except Exception as e:
                                logger.exception("An error occurred while processing the request")
                                st.session_state["predictive_result"] = {
                                    "success": False,
                                    "error": str(e)
                                }

                    result = st.session_state.get("predictive_result")

                    if result is not None:
                        if result.get("success", False):
                            st.success(
                                "Predictive analysis completed!"
                            )

                            st.subheader("Model Information")
                            st.write(
                                "Prediction Type:",
                                result.get("prediction_type", "Not available")
                            )
                            st.write(
                                "Target Column:",
                                result.get("target", target_column)
                            )
                            st.write(
                                "Training Records:",
                                result.get("training_rows", "Not available")
                            )
                            st.write(
                                "Testing Records:",
                                result.get("testing_rows", "Not available")
                            )

                            # MODEL PERFORMANCE
                            st.subheader("Model Performance")
                            metrics = result.get("metrics", {})

                            if metrics:
                                metric_cols = st.columns(len(metrics))

                                for i, (name, value) in enumerate(
                                    metrics.items()
                                ):
                                    try:
                                        if name in [
                                            "Accuracy",
                                            "Precision",
                                            "Recall",
                                            "F1 Score"
                                        ]:
                                            display_value = (
                                                f"{float(value) * 100:.2f}%"
                                            )
                                        else:
                                            display_value = (
                                                f"{float(value):,.4f}"
                                            )
                                    except (TypeError, ValueError):
                                        display_value = str(value)

                                    metric_cols[i].metric(
                                        name,
                                        display_value
                                    )
                            else:
                                st.info("No model metrics were returned.")

                            # ACTUAL VS PREDICTED
                            st.subheader(
                                "Actual vs Predicted Results"
                            )

                            prediction_df = result.get("predictions")

                            if (
                                isinstance(prediction_df, pd.DataFrame)
                                and not prediction_df.empty
                            ):
                                st.dataframe(
                                    prediction_df,
                                    width="stretch"
                                )

                                if (
                                    result.get("prediction_type")
                                    == "Regression"
                                    and {"Actual", "Predicted"}.issubset(
                                        prediction_df.columns
                                    )
                                ):
                                    fig = px.scatter(
                                        prediction_df,
                                        x="Actual",
                                        y="Predicted",
                                        title="Actual vs Predicted Values",
                                        template="plotly_white"
                                    )

                                    st.plotly_chart(
                                        fig,
                                        width="stretch"
                                    )

                                elif {"Actual", "Predicted"}.issubset(
                                    prediction_df.columns
                                ):
                                    st.subheader("Classification Results")

                                    comparison = pd.DataFrame({
                                        "Actual": prediction_df["Actual"].astype(str),
                                        "Predicted": prediction_df["Predicted"].astype(str)
                                    })

                                    st.dataframe(
                                        comparison,
                                        width="stretch"
                                    )

                                # FEATURE IMPORTANCE
                                importance_df = result.get(
                                    "feature_importance"
                                )

                                if (
                                    isinstance(importance_df, pd.DataFrame)
                                    and not importance_df.empty
                                    and {"Feature", "Importance"}.issubset(
                                        importance_df.columns
                                    )
                                ):
                                    st.subheader(
                                        "Important Prediction Features"
                                    )

                                    fig = px.bar(
                                        importance_df.sort_values(
                                            "Importance"
                                        ),
                                        x="Importance",
                                        y="Feature",
                                        orientation="h",
                                        title="Feature Importance",
                                        template="plotly_white"
                                    )

                                    st.plotly_chart(
                                        fig,
                                        width="stretch"
                                    )

                                csv_data = prediction_df.to_csv(
                                    index=False
                                ).encode("utf-8")

                                st.download_button(
                                    "📥 Download Prediction Results",
                                    data=csv_data,
                                    file_name="predictive_results.csv",
                                    mime="text/csv",
                                    key="download_predictive_results"
                                )
                            else:
                                st.warning(
                                    "The model did not return a valid "
                                    "prediction DataFrame."
                                )

                        else:
                            st.error(
                                "Prediction failed: "
                                + str(result.get("error", "Unknown error"))
                            )

                else:
                    st.warning(
                        "No suitable prediction target found. "
                        "Upload a dataset with at least 10 valid "
                        "records and a column containing multiple values."
                    )

            except Exception as e:
                logger.exception("An error occurred while processing the request")
                st.error(f"Predictive analytics failed: {e}")

            # ============================================================
            # STEP 15: ADVANCED MONTHLY TIME-SERIES FORECASTING
            # ============================================================

            st.divider()
            st.header("📈 Advanced Time-Series Forecasting")
            st.caption(
                "Analyze historical monthly sales and revenue, evaluate "
                "a baseline forecasting model, and estimate the next six months."
            )

            forecast_numeric_columns = df.select_dtypes(
                include="number"
            ).columns.tolist()

            forecast_date_detected = detect_date_column(df)
            forecast_sales_detected = detect_sales_column(df)
            forecast_revenue_detected = detect_revenue_column(df)

            forecast_date_options = df.columns.tolist()
            forecast_metric_options = ["None"] + forecast_numeric_columns

            if not forecast_date_options:
                st.warning("The uploaded dataset has no columns to select.")
            else:
                date_default_index = (
                    forecast_date_options.index(forecast_date_detected)
                    if forecast_date_detected in forecast_date_options
                    else 0
                )

                forecast_date_column = st.selectbox(
                    "Select the date column",
                    options=forecast_date_options,
                    index=date_default_index,
                    key="ts_date_column"
                )

                sales_default_index = (
                    forecast_metric_options.index(forecast_sales_detected)
                    if forecast_sales_detected in forecast_metric_options
                    else 0
                )
                revenue_default_index = (
                    forecast_metric_options.index(forecast_revenue_detected)
                    if forecast_revenue_detected in forecast_metric_options
                    else 0
                )

                forecast_col1, forecast_col2 = st.columns(2)
                with forecast_col1:
                    forecast_sales_column = st.selectbox(
                        "Select the sales / quantity column",
                        options=forecast_metric_options,
                        index=sales_default_index,
                        key="ts_sales_column",
                        help="Choose units sold or transaction quantity, not a monetary amount."
                    )
                with forecast_col2:
                    forecast_revenue_column = st.selectbox(
                        "Select the revenue column",
                        options=forecast_metric_options,
                        index=revenue_default_index,
                        key="ts_revenue_column",
                        help="Choose a monetary sales/revenue amount. Do not select profit unless you specifically want to forecast profit."
                    )

                st.info(
                    "Forecast frequency: Monthly | Forecast horizon: 6 months. "
                    "At least six months of valid historical data are required for each metric."
                )

                if st.button(
                    "🚀 Generate Monthly Sales & Revenue Forecast",
                    key="run_time_series_forecast"
                ):
                    try:
                        if (
                            forecast_sales_column == "None"
                            and forecast_revenue_column == "None"
                        ):
                            raise ValueError(
                                "Select at least one numeric sales or revenue column."
                            )

                        if (
                            forecast_sales_column != "None"
                            and forecast_sales_column == forecast_revenue_column
                        ):
                            raise ValueError(
                                "Sales and revenue columns cannot be the same. "
                                "Select separate columns or set one metric to None."
                            )

                        with st.spinner(
                            "Preparing monthly data and evaluating forecasts..."
                        ):
                            ts_result = forecast_time_series(
                                df=df,
                                date_column=forecast_date_column,
                                sales_column=(
                                    forecast_sales_column
                                    if forecast_sales_column != "None"
                                    else None
                                ),
                                revenue_column=(
                                    forecast_revenue_column
                                    if forecast_revenue_column != "None"
                                    else None
                                ),
                                periods=6
                            )

                        st.session_state["time_series_result"] = ts_result
                        st.success("Monthly forecasting completed.")

                    except Exception as e:
                        logger.exception("An error occurred while processing the request")
                        st.session_state["time_series_result"] = None
                        st.error(f"Time-series forecasting failed: {e}")

                # Results persist across Streamlit reruns until a new dataset
                # is uploaded or the user generates a new forecast.
                ts_result = st.session_state.get("time_series_result")

                if ts_result is not None:
                    st.subheader("Forecast Results")
                    st.caption(
                        f"Date field: {ts_result.get('date_column', 'Not available')} | "
                        f"Frequency: {ts_result.get('frequency', 'Monthly')} | "
                        f"Horizon: {ts_result.get('periods', 6)} periods"
                    )

                    metric_results = ts_result.get("results", {})
                    metric_errors = ts_result.get("errors", {})

                    for forecast_metric_name, forecast_metric_result in metric_results.items():
                        st.markdown(f"#### {forecast_metric_name} Forecast")

                        summary_col1, summary_col2, summary_col3 = st.columns(3)
                        summary_col1.metric(
                            "Historical Total",
                            f"{forecast_metric_result.get('total_historical', 0):,.2f}"
                        )
                        summary_col2.metric(
                            "Next Month Forecast",
                            f"{forecast_metric_result.get('next_period_forecast', 0):,.2f}"
                        )
                        summary_col3.metric(
                            "Next 6 Months Forecast",
                            f"{forecast_metric_result.get('forecast_total', 0):,.2f}"
                        )

                        history_result = forecast_metric_result.get("historical")
                        future_result = forecast_metric_result.get("forecast")

                        if (
                            isinstance(history_result, pd.DataFrame)
                            and not history_result.empty
                            and isinstance(future_result, pd.DataFrame)
                            and not future_result.empty
                        ):
                            actual_chart_data = pd.DataFrame({
                                "Date": pd.to_datetime(history_result["Date"]),
                                "Value": pd.to_numeric(history_result["Actual"], errors="coerce"),
                                "Series": "Historical actual"
                            })
                            forecast_chart_data = pd.DataFrame({
                                "Date": pd.to_datetime(future_result["Date"]),
                                "Value": pd.to_numeric(future_result["Forecast"], errors="coerce"),
                                "Series": "Future forecast"
                            })
                            combined_forecast_chart = pd.concat(
                                [actual_chart_data, forecast_chart_data],
                                ignore_index=True
                            ).dropna(subset=["Date", "Value"])

                            forecast_fig = px.line(
                                combined_forecast_chart,
                                x="Date",
                                y="Value",
                                color="Series",
                                markers=True,
                                title=f"Monthly {forecast_metric_name}: Actual vs Forecast",
                                template="plotly_white"
                            )
                            forecast_fig.update_layout(
                                height=450,
                                hovermode="x unified",
                                title_x=0.5
                            )
                            st.plotly_chart(
                                forecast_fig,
                                width="stretch",
                                key=f"ts_chart_{forecast_metric_name.lower()}"
                            )

                            st.markdown("**Six-month forecast table**")
                            st.dataframe(
                                future_result,
                                width="stretch",
                                hide_index=True
                            )

                            forecast_csv = future_result.to_csv(
                                index=False
                            ).encode("utf-8")
                            st.download_button(
                                f"📥 Download {forecast_metric_name} Forecast CSV",
                                data=forecast_csv,
                                file_name=f"{forecast_metric_name.lower()}_monthly_forecast.csv",
                                mime="text/csv",
                                key=f"download_ts_{forecast_metric_name.lower()}"
                            )
                        else:
                            st.warning(
                                f"The {forecast_metric_name.lower()} forecast did not return valid chart data."
                            )

                        st.markdown("**Backtest evaluation (held-out historical periods)**")
                        evaluation_metrics = forecast_metric_result.get("metrics", {})
                        eval_col1, eval_col2, eval_col3 = st.columns(3)
                        eval_col1.metric(
                            "MAE",
                            f"{evaluation_metrics.get('MAE', 'N/A')}"
                        )
                        eval_col2.metric(
                            "RMSE",
                            f"{evaluation_metrics.get('RMSE', 'N/A')}"
                        )
                        mape_value = evaluation_metrics.get("MAPE")
                        eval_col3.metric(
                            "MAPE",
                            f"{mape_value}%" if mape_value is not None else "N/A"
                        )
                        st.caption(
                            "MAE and RMSE are in the metric's original units. "
                            "MAPE is unavailable when the held-out actual values are all zero. "
                            "These scores evaluate historical holdout predictions, not future accuracy."
                        )
                        st.caption(
                            f"Model: {forecast_metric_result.get('model', 'Baseline forecasting model')}"
                        )
                        st.divider()

                    if metric_errors:
                        with st.expander("Forecasting notices"):
                            for failed_metric, failure_message in metric_errors.items():
                                st.warning(f"{failed_metric}: {failure_message}")

                    if not metric_results:
                        st.warning(
                            "No metric could be forecast. Check the selected columns "
                            "and ensure there are at least six months of valid history."
                        )

    # ========================================================
    # DOCUMENT ERROR HANDLING
    # ========================================================

    except pd.errors.EmptyDataError:
        st.error("The uploaded file is empty.")

    except pd.errors.ParserError:
        st.error(
            "Unable to read this file. Please check its format."
        )

    except Exception as e:
        logger.exception("An error occurred while processing the request")
        st.error(
            f"An error occurred while processing the document: {e}"
        )

else:
    st.info(
        "👆 Please upload a document to begin your analysis."
    )

    st.markdown(
        """
        ### Features of AI Data Analyst

        - 📊 Dataset overview
        - 🧠 AI-powered insights
        - ⚡ Automated data analysis
        - 🚨 AI anomaly detection
        - 🦙 Ollama-generated analysis report
        - 🏢 AI Business Intelligence & Decision Support
        - 🚀 Business Revenue Forecasting & Scenario Analysis
        - 💰 Profit Optimization & Demand/Inventory Planning
        - 🧠 Ollama AI Business Advisor
        - 🔍 Data quality report
        - 🧹 Automatic data cleaning
        - 🚨 Outlier detection
        - 📈 Interactive visualizations
        - 🔥 Correlation heatmap
        - 📥 Download cleaned dataset
        - 📄 Automated PDF reporting
        - 💼 AI Business Recommendations
        - 🤖 Predictive Analytics
        - 📈 Monthly Sales & Revenue Forecasting
        - 🗄️ Natural Language SQL Assistant
        - 📂 CSV, JSON, Excel, PDF, TXT and DOCX support
        """
    )


# ============================================================
# AI DATA ANALYST - SQL ASSISTANT
# THIS SECTION WORKS WITHOUT FILE UPLOAD
# ============================================================

st.divider()
st.header("🤖 AI Data Analyst - SQL Assistant")

st.write(
    "Ask questions about your MySQL database using natural language."
)

st.info("Example: What is my total sales revenue?")

question = st.text_input(
    "Ask your database a question:",
    placeholder="What is my total sales revenue?",
    key="sql_question"
)


# ============================================================
# SQL VALIDATION FUNCTION
# ============================================================

def validate_sql_query(query):
    if not isinstance(query, str) or not query.strip():
        return False, "Empty SQL query."

    query = (
        query.strip()
        .replace("```sql", "")
        .replace("```", "")
        .strip()
    )

    try:
        parsed_statements = [
            statement
            for statement in sqlparse.parse(query)
            if str(statement).strip()
        ]

        if len(parsed_statements) != 1:
            return False, "Only one SQL statement is allowed."

        statement = parsed_statements[0]

        if statement.get_type() != "SELECT":
            return False, "Only SELECT queries are allowed."

        return True, query

    except Exception as e:
        logger.exception("An error occurred while processing the request")
        return False, f"SQL validation failed: {e}"


# ============================================================
# ANALYZE DATABASE QUESTION
# ============================================================

if st.button("🔍 Analyze Data", key="analyze_sql_button"):
    if not question.strip():
        st.warning("Please enter a database question.")

    else:
        try:
            with st.spinner("AI is generating your SQL query..."):
                sql_query = generate_sql(question)

                if not sql_query:
                    raise ValueError(
                        "AI did not generate an SQL query."
                    )

                is_valid, validation_result = validate_sql_query(
                    sql_query
                )

                if not is_valid:
                    st.error(validation_result)

                else:
                    sql_query = validation_result

                    st.session_state["generated_sql"] = sql_query

                    st.subheader("📝 Generated SQL")
                    st.code(sql_query, language="sql")

                    with st.spinner("Executing SQL query..."):
                        results = execute_sql_query(sql_query)

                    if results is None:
                        st.warning(
                            "No results returned from the database."
                        )

                    else:
                        if not isinstance(results, pd.DataFrame):
                            results = pd.DataFrame(results)

                        st.session_state["sql_results"] = results

        except Exception as e:
            logger.exception("An error occurred while processing the request")
            st.error(f"SQL analysis failed: {e}")


# ============================================================
# DISPLAY SQL RESULTS
# ============================================================

if st.session_state["sql_results"] is not None:
    results = st.session_state["sql_results"]

    st.divider()
    st.subheader("📊 SQL Analysis Results")

    if not results.empty:
        st.dataframe(
            results,
            width="stretch"
        )

        st.subheader("📌 Summary")
        st.write(f"Total rows returned: {len(results)}")

        # ----------------------------------------------------
        # RECOMMENDED VISUALIZATION
        # ----------------------------------------------------

        st.divider()
        st.subheader("📈 Recommended Visualization")

        try:
            chart_results = results.copy()

            for col in chart_results.columns:
                converted = pd.to_numeric(
                    chart_results[col],
                    errors="coerce"
                )

                if converted.notna().all():
                    chart_results[col] = converted

            numeric_cols = chart_results.select_dtypes(
                include="number"
            ).columns.tolist()

            categorical_cols = chart_results.select_dtypes(
                include=["object", "category", "string"]
            ).columns.tolist()

            if numeric_cols and categorical_cols:
                x_col = categorical_cols[0]
                y_col = numeric_cols[0]

                st.write(
                    f"Recommended chart: {y_col} by {x_col}"
                )

                chart_data = chart_results[[x_col, y_col]]

                fig = px.bar(
                    chart_data,
                    x=x_col,
                    y=y_col,
                    title=f"{y_col} by {x_col}",
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

            elif numeric_cols:
                st.write("Recommended numeric visualization")
                st.bar_chart(
                    chart_results[numeric_cols],
                    width="stretch"
                )

            else:
                st.warning(
                    "No suitable numerical columns found "
                    "for visualization."
                )

        except Exception as e:
            logger.exception("An error occurred while processing the request")
            st.error(f"Visualization failed: {e}")

        # ----------------------------------------------------
        # DOWNLOAD SQL RESULTS
        # ----------------------------------------------------

        csv_results = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download SQL Results",
            data=csv_results,
            file_name="sql_analysis_results.csv",
            mime="text/csv",
            key="download_sql_results"
        )

    else:
        st.info(
            "The SQL query executed successfully but returned no rows."
        )


# ============================================================
# APPLICATION FOOTER
# ============================================================

st.divider()

st.caption(
    "AI-Powered Data Analyst | Built with Python, "
    "Streamlit, Pandas, Plotly, Scikit-learn, Ollama and MySQL"
)
