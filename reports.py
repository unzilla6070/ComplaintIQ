from io import BytesIO
import pandas as pd


def complaints_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def pdf_report(df: pd.DataFrame) -> bytes:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    except ImportError:
        raise RuntimeError("ReportLab is required for PDF export.")

    buffer = BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("ComplaintIQ Complaint Report", styles["Title"]),
        Spacer(1, 12),
        Paragraph(f"Records: {len(df)}", styles["Normal"]),
        Spacer(1, 12),
    ]
    columns = [
        column for column in [
            "ticket_id", "dataset_key", "title", "category", "department",
            "priority", "status", "created_at",
        ]
        if column in df.columns
    ]
    data = [columns]
    for row in df[columns].head(100).fillna("").itertuples(index=False, name=None):
        data.append([str(value)[:80] for value in row])
    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(table)
    document.build(story)
    return buffer.getvalue()
