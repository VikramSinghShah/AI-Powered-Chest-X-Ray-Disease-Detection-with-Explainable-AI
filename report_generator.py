from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    HRFlowable,
    Table,
    TableStyle,
    PageBreak,
    KeepTogether
)

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.enums import TA_CENTER
from reportlab.lib import colors

from datetime import datetime


# =====================================================
# PAGE NUMBER
# =====================================================

def add_page_number(canvas, doc):

    canvas.saveState()

    canvas.setFont(
        "Helvetica",
        9
    )

    page_num = canvas.getPageNumber()

    canvas.drawRightString(
        560,
        20,
        f"Page {page_num}"
    )

    canvas.restoreState()


# =====================================================
# REPORT GENERATOR
# =====================================================

def generate_report(
        prediction,
        confidence,
        top3_predictions,
        gradcam_path,
        difference,
        original_xray_path="uploaded_xray.png"
):

    pdf_file = "reports/xray_report.pdf"

    doc = SimpleDocTemplate(
        pdf_file,
        topMargin=8,
        bottomMargin=15,
        leftMargin=35,
        rightMargin=35
    )

    styles = getSampleStyleSheet()

    elements = []

    # =================================================
    # TITLE
    # =================================================

    title_style = styles["Title"]
    title_style.alignment = TA_CENTER
    title_style.spaceAfter = 2

    subtitle_style = styles["Italic"]
    subtitle_style.alignment = TA_CENTER

    elements.append(
        HRFlowable(
            width="100%",
            thickness=1,
            color=colors.black
        )
    )

    elements.append(Spacer(1, 2))

    elements.append(
        Paragraph(
            "Chest X-Ray Disease Detection Report",
            title_style
        )
    )

    elements.append(
        Paragraph(
            "<b>DenseNet121 + Explainable AI (Grad-CAM)</b>",
            subtitle_style
        )
    )

    elements.append(Spacer(1, 2))

    # =================================================
    # DATE
    # =================================================

    report_date = datetime.now().strftime(
        "%d-%m-%Y %H:%M:%S"
    )

    elements.append(
        Paragraph(
            f"<b>Report Generated:</b> {report_date}",
            styles["BodyText"]
        )
    )

    elements.append(Spacer(1, 4))

    # =================================================
    # CLINICAL ASSESSMENT
    # =================================================

    elements.append(
        Paragraph(
            "<b>Clinical Assessment</b>",
            styles["Heading2"]
        )
    )

    if confidence >= 0.80 and difference >= 0.15:

        elements.append(
            Paragraph(
                f"""
                <b>Primary Prediction:</b>
                <font color="red">
                <b>{prediction}</b>
                </font>
                """,
                styles["BodyText"]
            )
        )

        elements.append(
            Paragraph(
                f"<b>Confidence Score:</b> {confidence:.2%}",
                styles["BodyText"]
            )
        )

        elements.append(
            Paragraph(
                f"<b>Prediction Gap:</b> {difference:.2%}",
                styles["BodyText"]
            )
        )

    else:

        first_disease = top3_predictions[0][0]
        first_score = top3_predictions[0][1]

        second_disease = top3_predictions[1][0]
        second_score = top3_predictions[1][1]

        elements.append(
            Paragraph(
                """
                <font color="red">
                <b>UNCERTAIN DIAGNOSIS</b>
                </font>
                """,
                styles["BodyText"]
            )
        )

        elements.append(
            Paragraph(
                f"""
                <b>Most Likely Diagnosis:</b>
                {first_disease} ({first_score:.2%})
                """,
                styles["BodyText"]
            )
        )

        elements.append(
            Paragraph(
                f"""
                <b>Second Possible Diagnosis:</b>
                {second_disease} ({second_score:.2%})
                """,
                styles["BodyText"]
            )
        )

        elements.append(
            Paragraph(
                f"<b>Prediction Gap:</b> {difference:.2%}",
                styles["BodyText"]
            )
        )

        elements.append(
            Paragraph(
                """
                <b>Clinical Note:</b><br/><br/>

                Model confidence is below the recommended threshold.

                Findings should be reviewed together with:<br/>

                <b>• Patient Symptoms<br/></b>
                <b>• Medical History<br/></b>
                <b>• Laboratory Findings<br/></b>
                <b>• Radiologist Interpretation<br/></b>
                """,
                styles["BodyText"]
            )
        )

    # =================================================
    # RISK LEVEL
    # =================================================

    if confidence >= 0.90 and difference >= 0.20:

        risk_level = "High Confidence"

    elif confidence >= 0.80 and difference >= 0.15:

        risk_level = "Moderate Confidence"

    else:

        risk_level = "Low Confidence / Uncertain"

    elements.append(
        Paragraph(
            f"<b>Risk Level:</b> {risk_level}",
            styles["BodyText"]
        )
    )

    elements.append(Spacer(1, 5))

    # =================================================
    # TOP 3 PREDICTIONS
    # =================================================

    elements.append(
        Paragraph(
            "<b>Top-3 Disease Probabilities</b>",
            styles["Heading2"]
        )
    )

    for disease, score in top3_predictions:

        elements.append(
            Paragraph(
                f"<b>{disease}</b> : {score:.2%}",
                styles["BodyText"]
            )
        )

    elements.append(Spacer(1, 5))

    # =================================================
    # GRADCAM
    # =================================================

    elements.append(
        Paragraph(
            "<b>Grad-CAM Explainability Analysis</b>",
            styles["Heading2"]
        )
    )

    original_image = Image(
        original_xray_path,
        width=240,
        height=240
    )

    gradcam_image = Image(
        gradcam_path,
        width=240,
        height=240
    )

    image_table = Table(
        [
            [
                Paragraph(
                    "<b>Original X-Ray</b>",
                    styles["BodyText"]
                ),
                Paragraph(
                    "<b>Grad-CAM</b>",
                    styles["BodyText"]
                )
            ],
            [
                original_image,
                gradcam_image
            ]
        ],
        colWidths=[250, 250]
    )

    image_table.setStyle(
        TableStyle([
            ('ALIGN',(0,0),(-1,-1),'CENTER'),
            ('GRID',(0,0),(-1,-1),1,colors.black)
        ])
    )

    elements.append(
        image_table
    )

    elements.append(
        Spacer(1, 10)
    )

    # =================================================
    # RECOMMENDATION
    # =================================================

    elements.append(
        Paragraph(
            "<b>Clinical Recommendation</b>",
            styles["Heading3"]
        )
    )

    elements.append(
        Paragraph(
            "Model confidence is below the recommended threshold.",
            styles["BodyText"]
        )
    )

    elements.append(
        Paragraph(
            "Additional investigation, symptom review and expert radiological assessment are strongly recommended.",
            styles["BodyText"]
        )
    )

    
    # =================================================
    # PAGE BREAK
    # =================================================

    elements.append(
        PageBreak()
    )

    # =================================================
    # MODEL METRICS
    # =================================================

    performance_section = []

    performance_section.append(
        Paragraph(
            "<b>Model Performance Metrics</b>",
            styles["Heading2"]
        )
    )

    metrics_data = [
        ["Metric", "Value"],
        ["Accuracy", "92.00%"],
        ["Precision", "92.00%"],
        ["Recall", "92.00%"],
        ["F1 Score", "92.00%"],
        ["AUC", "98.80%"]
    ]

    metrics_table = Table(
        metrics_data,
        colWidths=[220, 180]
    )

    metrics_table.setStyle(
        TableStyle([
            ('BACKGROUND',(0,0),(-1,0),
             colors.HexColor("#2E4053")),

            ('TEXTCOLOR',(0,0),(-1,0),
             colors.white),

            ('FONTNAME',(0,0),(-1,0),
             'Helvetica-Bold'),

            ('ALIGN',(0,0),(-1,-1),
             'CENTER'),

            ('GRID',(0,0),(-1,-1),
             1,
             colors.black)
        ])
    )

    performance_section.append(
        metrics_table
    )

    elements.append(
        KeepTogether(
            performance_section
        )
    )

    elements.append(
        Spacer(1, 10)
    )

    # =================================================
    # DISCLAIMER
    # =================================================

    elements.append(
        Paragraph(
            "<b>Important Disclaimer</b>",
            styles["Heading3"]
        )
    )

    elements.append(
        Paragraph(
            """
            This AI-generated report is intended as a
            <b>clinical decision-support tool only</b>. 

            Predictions generated by this system
            should <b>not</b> be considered a final medical diagnosis.

            All findings must be reviewed and confirmed by a qualified
            healthcare professional before any treatment or patient management decisions are made.
            """,
            styles["BodyText"]
        )
    )

    elements.append(
        Spacer(1, 8)
    )

    # =================================================
    # FOOTER
    # =================================================

    elements.append(
        HRFlowable(
            width="100%",
            thickness=1,
            color=colors.black
        )
    )

    elements.append(
        Paragraph(
            "Generated by AI-Powered Chest X-Ray Disease Detection System",
            styles["Italic"]
        )
    )

    # =================================================
    # BUILD
    # =================================================

    doc.build(
        elements,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number
    )

    return pdf_file