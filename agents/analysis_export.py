
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch


def export_automated_analysis(analysis):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    elements = []

    elements.append(
        Paragraph(
            "AI-Powered Automated Data Analysis Report",
            styles["Title"]
        )
    )

    elements.append(Spacer(1, 0.3 * inch))

    profile = analysis.get("dataset_profile", {})

    elements.append(
        Paragraph("Dataset Overview", styles["Heading2"])
    )

    if "error" not in profile:

        elements.append(
            Paragraph(
                f"Total Rows: {profile.get('rows', 0)}",
                styles["Normal"]
            )
        )

        elements.append(
            Paragraph(
                f"Total Columns: {profile.get('columns', 0)}",
                styles["Normal"]
            )
        )

        elements.append(
            Paragraph(
                f"Duplicate Rows: {profile.get('duplicate_rows', 0)}",
                styles["Normal"]
            )
        )

    elements.append(Spacer(1, 0.2 * inch))

    elements.append(
        Paragraph("Detected Patterns", styles["Heading2"])
    )

    for pattern in analysis.get("detected_patterns", []):

        safe_pattern = (
            str(pattern)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

        elements.append(
            Paragraph(safe_pattern, styles["Normal"])
        )

        elements.append(Spacer(1, 5))

    elements.append(Spacer(1, 0.2 * inch))

    elements.append(
        Paragraph("Ollama AI Analysis", styles["Heading2"])
    )

    ai_text = str(analysis.get("ai_analysis", ""))

    for paragraph in ai_text.split("\n"):

        safe_text = (
            paragraph
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

        if safe_text.strip():

            elements.append(
                Paragraph(safe_text, styles["Normal"])
            )

            elements.append(Spacer(1, 6))

    doc.build(elements)

    buffer.seek(0)

    return buffer
