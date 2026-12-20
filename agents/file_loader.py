
import pandas as pd
import json

from io import BytesIO
from pypdf import PdfReader
from docx import Document


def load_document(uploaded_file):

    file_name = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    # =====================================
    # CSV FILE
    # =====================================

    if file_name.endswith(".csv"):

        df = pd.read_csv(BytesIO(file_bytes))
        return df, "CSV"

    # =====================================
    # JSON FILE
    # =====================================

    elif file_name.endswith(".json"):

        data = json.loads(file_bytes.decode("utf-8"))

        if isinstance(data, list):
            df = pd.json_normalize(data)

        elif isinstance(data, dict):
            # Convert a dictionary into a table
            list_values = [
                value for value in data.values()
                if isinstance(value, list)
            ]

            if len(list_values) == 1 and all(
                isinstance(item, dict) for item in list_values[0]
            ):
                df = pd.json_normalize(list_values[0])
            else:
                df = pd.json_normalize(data)

        else:
            raise ValueError("Unsupported JSON structure.")

        return df, "JSON"

    # =====================================
    # EXCEL FILE
    # =====================================

    elif file_name.endswith(".xlsx"):

        df = pd.read_excel(
            BytesIO(file_bytes),
            engine="openpyxl"
        )

        return df, "Excel"

    # =====================================
    # PDF FILE
    # =====================================

    elif file_name.endswith(".pdf"):

        pdf = PdfReader(BytesIO(file_bytes))

        extracted_data = []

        for page_number, page in enumerate(pdf.pages, start=1):

            text = page.extract_text() or ""

            extracted_data.append({
                "Page": page_number,
                "Content": text
            })

        df = pd.DataFrame(extracted_data)

        return df, "PDF"

    # =====================================
    # TEXT FILE
    # =====================================

    elif file_name.endswith(".txt"):

        text = file_bytes.decode(
            "utf-8",
            errors="replace"
        )

        lines = text.splitlines()

        df = pd.DataFrame({
            "Content": lines
        })

        return df, "TXT"

    # =====================================
    # WORD DOCUMENT
    # =====================================

    elif file_name.endswith(".docx"):

        document = Document(BytesIO(file_bytes))

        paragraphs = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        extracted_data = []

        for paragraph in paragraphs:
            extracted_data.append({
                "Content": paragraph
            })

        # Extract Word tables too
        for table_number, table in enumerate(
            document.tables, start=1
        ):

            for row_number, row in enumerate(
                table.rows, start=1
            ):

                extracted_data.append({
                    "Content": " | ".join(
                        cell.text for cell in row.cells
                    ),
                    "Table": table_number,
                    "Row": row_number
                })

        df = pd.DataFrame(extracted_data)

        return df, "DOCX"

    else:

        raise ValueError(
            "Unsupported file format. "
            "Please upload CSV, JSON, XLSX, PDF, TXT or DOCX."
        )
