
import os
import pandas as pd
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch


def generate_pdf_report(df, insights, output_path="reports/generated_reports/analysis_report.pdf"):

    if df is None or df.empty:
        raise ValueError("No data available to generate report.")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4
    )

    styles = getSampleStyleSheet()
    elements = []

    # Title
    elements.append(
        Paragraph("AI DATA ANALYST REPORT", styles["Title"])
    )

    elements.append(Spacer(1, 20))

    # Dataset overview
    elements.append(
        Paragraph("1. Dataset Overview", styles["Heading2"])
    )

    overview = [
        ["Metric", "Value"],
        ["Total Rows", str(len(df))],
        ["Total Columns", str(len(df.columns))],
        ["Missing Values", str(df.isnull().sum().sum())],
        ["Duplicate Rows", str(df.duplicated().sum())]
    ]

    table = Table(overview, colWidths=[200, 200])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E78")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    elements.append(table)
    elements.append(Spacer(1, 20))

    # AI Insights
    elements.append(
        Paragraph("2. AI Generated Insights", styles["Heading2"])
    )

    if insights:
        for insight in insights:
            elements.append(
                Paragraph(str(insight), styles["BodyText"])
            )
            elements.append(Spacer(1, 8))
    else:
        elements.append(
            Paragraph("No insights available.", styles["BodyText"])
        )

    # Numeric analysis
    elements.append(Spacer(1, 15))
    elements.append(
        Paragraph("3. Statistical Analysis", styles["Heading2"])
    )

    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:
        stats = numeric_df.describe().round(2)
        stats_data = [["Statistic"] + [str(col) for col in stats.columns]]

        for index, row in stats.iterrows():
            stats_data.append(
                [str(index)] + [str(value) for value in row]
            )

        stats_table = Table(stats_data, repeatRows=1)

        stats_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E78")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("PADDING", (0, 0), (-1, -1), 5)
        ]))

        elements.append(stats_table)

    doc.build(elements)

    return output_path
