"""Patient risk report generation (PDF via ReportLab + plain-text fallback)."""
from __future__ import annotations

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

import config


def _styles():
    base = getSampleStyleSheet()
    base.add(ParagraphStyle(
        name="TitleCustom", parent=base["Title"],
        textColor=colors.HexColor(config.COLORS["primary"]),
        fontSize=18, spaceAfter=6,
    ))
    base.add(ParagraphStyle(
        name="H2Custom", parent=base["Heading2"],
        textColor=colors.HexColor(config.COLORS["text"]),
        fontSize=12, spaceBefore=10, spaceAfter=4,
    ))
    base.add(ParagraphStyle(
        name="BodyCustom", parent=base["BodyText"],
        fontSize=10, leading=14,
    ))
    base.add(ParagraphStyle(
        name="Disclaimer", parent=base["Italic"], fontSize=8,
        textColor=colors.HexColor("#8a4b4b"),
    ))
    return base


def build_report(patient_ref: str, inputs: dict, assessment: dict,
                 contributions: list[dict] | None = None,
                 explanation_text: str | None = None) -> bytes:
    """Return PDF bytes for a patient risk report."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm)
    styles = _styles()
    story = []

    story.append(Paragraph(config.APP_TITLE, styles["TitleCustom"]))
    story.append(Paragraph("Patient Risk Assessment Report — Research "
                           "Prototype", styles["BodyCustom"]))
    story.append(Spacer(1, 0.4 * cm))

    meta = [
        ["Patient Reference ID", patient_ref],
        ["Date of Assessment", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ["Dataset", config.DATASET_NAME],
        ["Model", "Weighted soft-voting ensemble (RF + XGBoost + GB) "
                 "+ LR/SVM/MLP baselines"],
        ["Scope", "Classifies this existing sample only — does not predict "
                  "future cancer"],
    ]
    t = Table(meta, colWidths=[5 * cm, 11 * cm])
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 9),
        ("FONT", (1, 0), (1, -1), "Helvetica", 9),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Assessment Result", styles["H2Custom"]))
    result = [
        ["Predicted Class", assessment["predicted_label"]],
        ["Estimated Malignant Probability", f"{assessment['malignant_probability']:.3f}"],
        ["Risk Category", assessment["risk_label"]],
        ["Risk Thresholds (low < {low:.2f}, med < {med:.2f}, else high)".format(
            low=config.RISK_THRESHOLDS["low_max"],
            med=config.RISK_THRESHOLDS["medium_max"])],
    ]
    t2 = Table(result, colWidths=[7 * cm, 9 * cm])
    t2.setStyle(TableStyle([
        ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 9),
        ("FONT", (1, 0), (1, -1), "Helvetica", 9),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EDF5F5")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#bcd")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t2)

    if inputs:
        story.append(Paragraph("Input Measurements", styles["H2Custom"]))
        rows = [["Feature", "Value"]]
        for k, v in inputs.items():
            rows.append([k, f"{v:.4f}" if isinstance(v, float) else str(v)])
        t3 = Table(rows, colWidths=[10 * cm, 6 * cm], repeatRows=1)
        t3.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
            ("FONT", (0, 1), (-1, -1), "Helvetica", 8),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(config.COLORS["primary"])),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cccccc")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(t3)

    if contributions:
        story.append(Paragraph("Top Contributing Features (SHAP)", styles["H2Custom"]))
        rows = [["Feature", "SHAP Value", "Direction"]]
        for c in contributions:
            direction = "increases risk" if c["shap_value"] > 0 else "decreases risk"
            rows.append([c["feature"], f"{c['shap_value']:+.4f}", direction])
        t4 = Table(rows, colWidths=[8 * cm, 4 * cm, 4 * cm], repeatRows=1)
        t4.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
            ("FONT", (0, 1), (-1, -1), "Helvetica", 8),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(config.COLORS["primary"])),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cccccc")),
        ]))
        story.append(t4)

    if explanation_text:
        story.append(Paragraph("Model Explanation", styles["H2Custom"]))
        story.append(Paragraph(explanation_text, styles["BodyCustom"]))

    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph(config.DISCLAIMER, styles["Disclaimer"]))
    doc.build(story)
    buf.seek(0)
    return buf.getvalue()
