
from datetime import datetime
from io import BytesIO
from uuid import uuid4

from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table,
    TableStyle,
    HRFlowable,
    KeepTogether,
)


CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]

DISCLAIMER = (
    "IMPORTANT: RETINA AI is an academic deep learning research "
    "prototype. This report is generated for educational and research "
    "purposes only. It is not a medical diagnosis, does not replace "
    "professional ophthalmological examination, and must not be used "
    "to make clinical or treatment decisions."
)


def _make_image(image_bytes, max_width, max_height):
    """Convert image bytes into a ReportLab image while preserving aspect ratio."""
    with PILImage.open(BytesIO(image_bytes)) as source:
        source = source.convert("RGB")
        width, height = source.size

        buffer = BytesIO()
        source.save(buffer, format="PNG")
        buffer.seek(0)

    scale = min(max_width / width, max_height / height)

    return Image(
        buffer,
        width=width * scale,
        height=height * scale,
    )


def generate_result_report(
    prediction,
    original_image_bytes,
    filename,
    heatmap_bytes=None,
    overlay_bytes=None,
):
    """
    Generate a downloadable PDF report for one RETINA AI prediction.

    Returns:
        tuple: (pdf_bytes, report_id, generated_at)
    """

    if not isinstance(prediction, dict):
        raise ValueError("Prediction must be a dictionary.")

    predicted_class = prediction.get("predicted_class")
    confidence = prediction.get("confidence")
    probabilities = prediction.get("probabilities")

    if predicted_class not in CLASS_NAMES:
        raise ValueError("Invalid predicted severity class.")

    if not isinstance(confidence, (int, float)):
        raise ValueError("Invalid prediction confidence.")

    if not 0 <= confidence <= 100:
        raise ValueError("Confidence must be between 0 and 100.")

    if not isinstance(probabilities, dict):
        raise ValueError("Prediction probabilities are missing.")

    if set(probabilities.keys()) != set(CLASS_NAMES):
        raise ValueError("Probability classes do not match the five DR classes.")

    for class_name in CLASS_NAMES:
        value = probabilities[class_name]

        if not isinstance(value, (int, float)) or not 0 <= value <= 100:
            raise ValueError(f"Invalid probability for {class_name}.")

    if not original_image_bytes:
        raise ValueError("Original retinal image is required.")

    # Validate uploaded image before creating the PDF.
    try:
        with PILImage.open(BytesIO(original_image_bytes)) as source:
            source.verify()
    except Exception as error:
        raise ValueError("The uploaded retinal image is invalid.") from error

    # Validate optional Grad-CAM images.
    for optional_image in (heatmap_bytes, overlay_bytes):
        if optional_image is not None:
            try:
                with PILImage.open(BytesIO(optional_image)) as source:
                    source.verify()
            except Exception as error:
                raise ValueError("A Grad-CAM image is invalid.") from error

    report_id = f"RETINA-{uuid4().hex[:12].upper()}"
    generated_at = datetime.now().astimezone()

    pdf_buffer = BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=17 * mm,
        title="RETINA AI - Result Report",
        author="RETINA AI",
        subject="Diabetic Retinopathy Research Prediction Report",
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontSize=23,
            leading=29,
            textColor=colors.HexColor("#12304A"),
            alignment=TA_CENTER,
            spaceAfter=5,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontSize=13,
            leading=17,
            textColor=colors.HexColor("#126E75"),
            spaceBefore=12,
            spaceAfter=7,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SmallText",
            parent=styles["Normal"],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#475569"),
        )
    )

    styles.add(
        ParagraphStyle(
            name="Disclaimer",
            parent=styles["Normal"],
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#7C2D12"),
        )
    )

    story = []

    # Header
    story.append(Paragraph("RETINA AI", styles["ReportTitle"]))
    story.append(
        Paragraph(
            "DIABETIC RETINOPATHY - IMAGE ANALYSIS REPORT",
            ParagraphStyle(
                name="ReportSubtitle",
                parent=styles["Normal"],
                alignment=TA_CENTER,
                fontSize=10,
                textColor=colors.HexColor("#64748B"),
            ),
        )
    )

    story.append(Spacer(1, 9))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#CBD5E1")))
    story.append(Spacer(1, 10))

    # Report metadata
    metadata = [
        ["Report ID", report_id],
        ["Generated", generated_at.strftime("%d %B %Y, %I:%M:%S %p %Z")],
        ["Image filename", str(filename)],
        ["Model output", "Five-class DR severity classification"],
        ["Model architecture", "EfficientNet-B0 (ImageNet pretrained)"],
        ["Training approach", "Partial fine-tuning + Class-Weighted Loss"],
        ["Checkpoint", "efficientnet_b0_class_weighted_best.pth"],
    ]

    metadata_table = Table(metadata, colWidths=[38 * mm, 130 * mm])

    metadata_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF2F8")),
            ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#12304A")),
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ])
    )

    story.append(metadata_table)

    # Prediction summary
    story.append(Paragraph("Prediction Summary", styles["SectionHeading"]))

    summary_data = [
        ["Predicted Severity", predicted_class],
        ["Model Confidence", f"{confidence:.2f}%"],
    ]

    summary_table = Table(summary_data, colWidths=[55 * mm, 113 * mm])

    summary_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E6F4F1")),
            ("BACKGROUND", (1, 0), (1, -1), colors.HexColor("#F0FDF4")),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 11),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#12304A")),
            ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#A7CFC5")),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 9),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ])
    )

    story.append(summary_table)

    # Class probabilities
    story.append(
        Paragraph("Five-Class Probability Distribution", styles["SectionHeading"])
    )

    probability_data = [["Severity Class", "Model Probability"]]

    for class_name in CLASS_NAMES:
        probability_data.append([
            class_name,
            f"{float(probabilities[class_name]):.2f}%",
        ])

    probability_table = Table(
        probability_data,
        colWidths=[100 * mm, 68 * mm],
        repeatRows=1,
    )

    probability_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12304A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                colors.white,
                colors.HexColor("#F1F5F9"),
            ]),
            ("ALIGN", (1, 0), (1, -1), "RIGHT"),
            ("LEFTPADDING", (0, 0), (-1, -1), 9),
            ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ])
    )

    story.append(probability_table)

    # Original retinal image
    story.append(Paragraph("Uploaded Retinal Image", styles["SectionHeading"]))

    story.append(
        _make_image(
            original_image_bytes,
            max_width=145 * mm,
            max_height=85 * mm,
        )
    )

    # Optional Grad-CAM section
    if heatmap_bytes is not None or overlay_bytes is not None:

        story.append(
            Paragraph("Grad-CAM Visual Explanation", styles["SectionHeading"])
        )

        if heatmap_bytes is not None and overlay_bytes is not None:

            heatmap = _make_image(
                heatmap_bytes,
                max_width=78 * mm,
                max_height=65 * mm,
            )

            overlay = _make_image(
                overlay_bytes,
                max_width=78 * mm,
                max_height=65 * mm,
            )

            explanation_table = Table(
                [
                    [heatmap, overlay],
                    ["Grad-CAM Heatmap", "Grad-CAM Overlay"],
                ],
                colWidths=[84 * mm, 84 * mm],
            )

            explanation_table.setStyle(
                TableStyle([
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 1), (-1, 1), 8),
                    ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#475569")),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ])
            )

            story.append(explanation_table)

        else:
            story.append(
                Paragraph(
                    "A complete Grad-CAM heatmap and overlay pair "
                    "was not available for this report.",
                    styles["SmallText"],
                )
            )

        story.append(Spacer(1, 5))
        story.append(
            Paragraph(
                "Grad-CAM visualizations illustrate model activation "
                "patterns. They do not prove that a particular lesion "
                "or anatomical feature caused the prediction.",
                styles["SmallText"],
            )
        )

    else:
        story.append(Paragraph("Grad-CAM Explanation", styles["SectionHeading"]))
        story.append(
            Paragraph(
                "No Grad-CAM explanation was generated when this report "
                "was created.",
                styles["SmallText"],
            )
        )

    # Disclaimer
    story.append(Spacer(1, 14))
    story.append(Paragraph("Important Disclaimer", styles["SectionHeading"]))

    disclaimer_table = Table(
        [[Paragraph(DISCLAIMER, styles["Disclaimer"])]],
        colWidths=[168 * mm],
    )

    disclaimer_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF7ED")),
            ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#FDBA74")),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ])
    )

    story.append(disclaimer_table)

    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "Generated automatically by RETINA AI | "
            "Academic Deep Learning Capstone Project",
            styles["SmallText"],
        )
    )

    document.build(story)

    pdf_bytes = pdf_buffer.getvalue()
    pdf_buffer.close()

    return pdf_bytes, report_id, generated_at
