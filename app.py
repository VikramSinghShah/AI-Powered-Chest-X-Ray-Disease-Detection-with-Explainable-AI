import streamlit as st
import pandas as pd
import plotly.express as px
import hashlib

from datetime import datetime

from predict import predict_xray
from gradcam import save_gradcam
from report_generator import generate_report
from database import save_prediction, get_predictions


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Chest X-Ray AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# HELPER: METRIC CARD (always readable, centered)
# =====================================================

def metric_card(label, value, icon="", variant="main", sublabel=""):
    """
    Returns HTML for a metric card with a visible label, value and an
    optional sub-label (used to show the predicted class name).
    Built as a single line so Streamlit does not treat it as a code block.
    """
    icon_html = f"{icon} " if icon else ""
    sub_html = f'<div class="metric-card-sub">{sublabel}</div>' if sublabel else ""
    return (
        f'<div class="metric-card {variant}">'
        f'<div class="metric-card-label">{icon_html}{label}</div>'
        f'<div class="metric-card-value">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown(
    """
    <style>
    /* Overall page */
    .stApp {
        background: #f4f7fb;
        color: #172033;
        font-family: Arial, sans-serif;
    }

    [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 1500px;
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        padding-left: 2.2rem;
        padding-right: 2.2rem;
    }

    /* Top header bar: match the page so the Deploy / menu text is visible */
    header[data-testid="stHeader"] {
        background: #f4f7fb !important;
    }

    header[data-testid="stHeader"] *,
    [data-testid="stToolbar"] * {
        color: #24364b !important;
    }

    /* Sidebar: force dark, readable text on the light-blue background */
    section[data-testid="stSidebar"] {
        background: #eaf2fb !important;
        border-right: 1px solid #d8e4f0;
    }

    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] li,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] small,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #24364b !important;
        font-size: 0.96rem !important;
        line-height: 1.65 !important;
        opacity: 1 !important;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #102b4e !important;
        font-weight: 750 !important;
    }

    /* Typography */
    h1 {
        color: #10233f !important;
        font-size: 2.15rem !important;
        font-weight: 750 !important;
        line-height: 1.25 !important;
    }

    h2 {
        color: #17365d !important;
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        margin-top: 1.2rem !important;
    }

    h3 {
        color: #203b5c !important;
        font-size: 1.2rem !important;
        font-weight: 700 !important;
    }

    p, label, li, .stMarkdown {
        font-size: 1rem;
        line-height: 1.55;
    }

    /* Hero */
    .hero-card {
        background: linear-gradient(115deg, #102b4e 0%, #176b87 58%, #2b91a3 100%);
        padding: 2rem 1.5rem;
        border-radius: 18px;
        margin-bottom: 1.25rem;
        text-align: center;
        box-shadow: 0 8px 24px rgba(20, 55, 85, 0.14);
    }

    .hero-card h1 {
        color: #ffffff !important;
        margin: 0 0 0.55rem 0;
        font-size: 2rem !important;
    }

    .hero-card p {
        color: #e6f4fb !important;
        margin: 0;
        font-size: 1.05rem !important;
    }

    /* Custom metric cards (label + value, centered, always visible) */
    .metric-card {
        background: #ffffff;
        border: 1px solid #dce7f2;
        border-radius: 14px;
        padding: 1rem 1.1rem;
        box-shadow: 0 3px 12px rgba(15, 40, 70, 0.06);
        text-align: center;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-height: 112px;
    }

    .metric-card-label {
        color: #40536b;
        font-size: 1rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
        text-align: center;
        width: 100%;
    }

    .metric-card-value {
        color: #142d4e;
        font-size: 1.85rem;
        font-weight: 750;
        line-height: 1.2;
        text-align: center;
        width: 100%;
    }

    /* Class name shown under the percentage (e.g. COVID, Lung_Opacity) */
    .metric-card-sub {
        color: #176b87;
        font-size: 1rem;
        font-weight: 700;
        margin-top: 0.3rem;
        text-align: center;
        width: 100%;
    }

    /* Sidebar variant: slightly smaller, with spacing between cards */
    .metric-card.sidebar {
        min-height: auto;
        padding: 0.75rem 0.85rem;
        margin-bottom: 0.75rem;
        border-radius: 12px;
        border: 1px solid #d4e1ee;
        box-shadow: none;
    }

    .metric-card.sidebar .metric-card-label {
        color: #24364b;
        font-size: 0.95rem;
        margin-bottom: 0.15rem;
    }

    .metric-card.sidebar .metric-card-value {
        color: #102b4e;
        font-size: 1.45rem;
    }

    /* Alerts and containers */
    div[data-testid="stAlert"] {
        border-radius: 12px;
        font-size: 0.98rem;
    }

    /* ---------- File uploader: light, visible and clearly clickable ---------- */
    div[data-testid="stFileUploader"] {
        background: #ffffff;
        border: 2px dashed #5b9bd5;
        border-radius: 14px;
        padding: 0.9rem;
    }

    div[data-testid="stFileUploader"] label,
    div[data-testid="stFileUploader"] label *,
    div[data-testid="stWidgetLabel"] *,
    div[data-testid="stFileUploader"] small {
        color: #17365d !important;
        font-weight: 650 !important;
        opacity: 1 !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #eaf3fc !important;
        border: 2px dashed #3d7ab8 !important;
        border-radius: 12px !important;
        padding: 1.2rem 1rem !important;
    }

    [data-testid="stFileUploaderDropzone"] *,
    [data-testid="stFileUploaderDropzoneInstructions"] * {
        color: #24364b !important;
        -webkit-text-fill-color: #24364b !important;
        opacity: 1 !important;
    }

    [data-testid="stFileUploaderDropzone"] svg {
        color: #3d7ab8 !important;
        fill: #3d7ab8 !important;
    }

    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stFileUploaderDropzone"] button * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background: #176b87 !important;
        border: none !important;
        border-radius: 9px !important;
        font-weight: 650 !important;
        padding: 0.5rem 1.1rem !important;
    }

    [data-testid="stFileUploaderDropzone"] button:hover {
        background: #102b4e !important;
    }

    /* Name / size of the file after it is uploaded */
    [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploaderFile"] * {
        color: #24364b !important;
        -webkit-text-fill-color: #24364b !important;
        opacity: 1 !important;
    }

    /* Buttons */
    .stDownloadButton button {
        border-radius: 9px;
        min-height: 2.8rem;
        font-weight: 650;
    }

    /* Images */
    [data-testid="stImage"] img {
        border-radius: 12px;
    }

    /* Dividers */
    hr {
        border-color: #dce5ef;
        margin-top: 1.5rem;
        margin-bottom: 1.5rem;
    }

    /* Make content easier to read on smaller screens */
    @media (max-width: 900px) {
        [data-testid="stAppViewContainer"] .main .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }

        h1 {
            font-size: 1.65rem !important;
        }

        h2 {
            font-size: 1.3rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown("## 🩺 Chest X-Ray AI")
    st.caption("Healthcare Intelligence Platform")
    st.divider()

    st.markdown("### Platform Features")
    st.markdown(
        """
        - ✅ DenseNet121 model
        - ✅ Explainable AI
        - ✅ Grad-CAM visualization
        - ✅ PDF report generation
        - ✅ Disease prediction analytics
        """
    )

    st.divider()
    st.markdown("### Model Performance")

    # Center-aligned metric cards
    st.markdown(metric_card("Accuracy", "92.00%", variant="sidebar"), unsafe_allow_html=True)
    st.markdown(metric_card("Precision", "92.00%", variant="sidebar"), unsafe_allow_html=True)
    st.markdown(metric_card("Recall", "92.00%", variant="sidebar"), unsafe_allow_html=True)
    st.markdown(metric_card("F1 Score", "92.00%", variant="sidebar"), unsafe_allow_html=True)
    st.markdown(metric_card("AUC", "98.80%", variant="sidebar"), unsafe_allow_html=True)

    st.caption("Performance values should reflect your final held-out test evaluation.")


# =====================================================
# HERO SECTION
# =====================================================

st.markdown(
    """
    <div class="hero-card">
        <h1>🩺 AI Powered Chest X-Ray Disease Detection</h1>
        <p>DenseNet121 &nbsp; | &nbsp; Explainable AI &nbsp; | &nbsp; Grad-CAM</p>
    </div>
    """,
    unsafe_allow_html=True
)


# =====================================================
# KPI CARDS
# =====================================================

st.markdown("### Model Performance Overview")

k1, k2, k3, k4 = st.columns(4)

k1.markdown(metric_card("Accuracy", "92.00%", icon="🎯"), unsafe_allow_html=True)
k2.markdown(metric_card("Precision", "92.00%", icon="📈"), unsafe_allow_html=True)
k3.markdown(metric_card("Recall", "92.00%", icon="🔍"), unsafe_allow_html=True)
k4.markdown(metric_card("AUC", "98.80%", icon="🏆"), unsafe_allow_html=True)


# =====================================================
# DISCLAIMER
# =====================================================

st.warning(
    "⚠️ **Educational use only:** This AI system is intended for educational "
    "and screening purposes. It must not be used as a standalone diagnostic tool."
)


# =====================================================
# FILE UPLOAD
# =====================================================

st.markdown("## 📤 Upload Chest X-Ray")
st.write("Upload a chest X-ray image in PNG, JPG or JPEG format to view the model output.")

uploaded_file = st.file_uploader(
    "Choose an X-ray image",
    type=["png", "jpg", "jpeg"],
    help="Supported formats: PNG, JPG and JPEG"
)


# =====================================================
# PREDICTION BLOCK
# =====================================================

if uploaded_file is not None:

    image_path = "uploaded_xray.png"

    uploaded_bytes = uploaded_file.getvalue()

    with open(image_path, "wb") as f:
        f.write(uploaded_bytes)

    upload_fingerprint = hashlib.md5(uploaded_bytes).hexdigest()

    (
        prediction,
        confidence,
        confidence_level,
        actual_prediction,
        top3_predictions,
        difference
    ) = predict_xray(image_path)

    st.divider()
    st.markdown("## 🧾 Prediction Results")

    image_col, result_col = st.columns([1, 1.15], gap="large")

    # Original image
    with image_col:
        st.markdown("### 🫁 Uploaded Chest X-Ray")
        st.image(
            image_path,
            caption="Original uploaded X-ray",
            use_container_width=True
        )

    # Diagnosis summary
    with result_col:
        st.markdown("### 📋 AI Diagnosis Summary")

        if prediction == "Uncertain":
            st.warning("⚠️ **Uncertain prediction**")
            st.info(f"Most likely model class: **{actual_prediction}**")
        elif actual_prediction == "Normal":
            st.success(f"✅ **Model prediction: {actual_prediction}**")
        else:
            st.error(f"⚠️ **Model prediction: {actual_prediction}**")

        # Names of the two best predicted classes
        best_name = top3_predictions[0][0]
        second_name = top3_predictions[1][0]

        c1, c2 = st.columns(2)
        c1.markdown(
            metric_card(
                "Model Confidence",
                f"{confidence:.2%}",
                sublabel=f"🏷️ {best_name}"
            ),
            unsafe_allow_html=True
        )
        c2.markdown(
            metric_card(
                "Prediction Gap",
                f"{difference:.2%}",
                sublabel=f"{best_name} vs {second_name}"
            ),
            unsafe_allow_html=True
        )

        st.markdown("**Confidence score**")
        st.progress(max(0.0, min(float(confidence), 1.0)))
        st.write(f"Confidence category: **{confidence_level}**")

        if difference < 0.10:
            st.error(
                "⚠️ **High prediction uncertainty:** The top class probabilities "
                "are close. Manual review is recommended."
            )
        elif difference < 0.20:
            st.warning(
                "Moderate uncertainty detected. Review the alternative class "
                "probabilities carefully."
            )
        else:
            st.info(
                "The top prediction is separated from the next prediction by "
                "a larger probability gap. This does not confirm a diagnosis."
            )

    # =================================================
    # TOP 3 PREDICTIONS
    # =================================================

    st.divider()
    st.markdown("## 📊 Top 3 Model Predictions")

    top3_df = pd.DataFrame(
        top3_predictions,
        columns=["Disease", "Probability"]
    )

    # Colours used for all chart text so everything stays readable
    CHART_TEXT = "#20334d"
    CHART_TITLE = "#17365d"
    CHART_GRID = "#dfe7f0"
    CHART_AXIS_LINE = "#8fa5bc"

    fig = px.bar(
        top3_df,
        x="Disease",
        y="Probability",
        color="Probability",
        # Starts at a visible medium blue so low-probability bars are not washed out
        color_continuous_scale=["#7fb3d9", "#1f6fae", "#0b2a57"],
        text_auto=".2%"
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        textfont=dict(size=15, color=CHART_TEXT)
    )

    fig.update_layout(
        template="plotly_white",
        height=420,
        margin=dict(l=25, r=25, t=70, b=55),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(size=14, color=CHART_TEXT),
        title=dict(
            text="Predicted Probability by Class",
            font=dict(size=20, color=CHART_TITLE)
        ),
        xaxis=dict(
            title=dict(
                text="Disease class",
                font=dict(size=15, color=CHART_TITLE)
            ),
            tickfont=dict(size=14, color=CHART_TEXT),
            showline=True,
            linecolor=CHART_AXIS_LINE,
            showgrid=False
        ),
        yaxis=dict(
            title=dict(
                text="Predicted probability",
                font=dict(size=15, color=CHART_TITLE)
            ),
            tickfont=dict(size=14, color=CHART_TEXT),
            tickformat=".0%",
            rangemode="tozero",
            showline=True,
            linecolor=CHART_AXIS_LINE,
            showgrid=True,
            gridcolor=CHART_GRID,
            zeroline=True,
            zerolinecolor=CHART_AXIS_LINE
        ),
        coloraxis_colorbar=dict(
            title=dict(
                text="Probability",
                font=dict(size=13, color=CHART_TITLE)
            ),
            tickfont=dict(size=12, color=CHART_TEXT),
            tickformat=".0%"
        )
    )

    # theme=None stops Streamlit from overriding the chart colours
    st.plotly_chart(fig, use_container_width=True, theme=None)

    # =================================================
    # AI INTERPRETATION
    # =================================================

    st.markdown("## 🧠 AI Interpretation")

    top1 = top3_predictions[0]
    top2 = top3_predictions[1]

    interpretation_col1, interpretation_col2 = st.columns(2)

    with interpretation_col1:
        st.info(
            f"**Top prediction**\n\n"
            f"{top1[0]}\n\n"
            f"Probability: **{top1[1]:.2%}**"
        )

    with interpretation_col2:
        st.info(
            f"**Second prediction**\n\n"
            f"{top2[0]}\n\n"
            f"Probability: **{top2[1]:.2%}**"
        )

    st.caption(
        f"Difference between the top two class probabilities: {difference:.2%}. "
        "These are model probabilities, not confirmed disease probabilities."
    )

    # =================================================
    # GRAD-CAM
    # =================================================

    st.divider()
    st.markdown("## 🔥 Explainable AI Analysis")
    st.write(
        "Grad-CAM highlights image regions that influenced the model output. "
        "It should be interpreted as a model explanation, not as proof of disease."
    )

    gradcam_path = save_gradcam(image_path)

    grad_col1, grad_col2 = st.columns(2, gap="large")

    with grad_col1:
        st.markdown("### Original X-Ray")
        st.image(
            image_path,
            caption="Original chest X-ray",
            use_container_width=True
        )

    with grad_col2:
        st.markdown("### Grad-CAM Heatmap")
        st.image(
            gradcam_path,
            caption="Model attention visualization",
            use_container_width=True
        )

    # =================================================
    # DATABASE
    # =================================================

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Avoid inserting the same uploaded image repeatedly on ordinary reruns.
    if st.session_state.get("last_saved_upload") != upload_fingerprint:
        save_prediction(
            timestamp,
            actual_prediction,
            confidence
        )
        st.session_state["last_saved_upload"] = upload_fingerprint

    # =================================================
    # PDF REPORT
    # =================================================

    pdf_path = generate_report(
        actual_prediction,
        confidence,
        top3_predictions,
        gradcam_path,
        difference,
        image_path
    )

    st.divider()
    st.markdown("## 📄 Download Prediction Report")
    st.write("Generate and download a PDF containing the prediction results.")

    with open(pdf_path, "rb") as pdf_file:
        st.download_button(
            label="📥 Download PDF Report",
            data=pdf_file,
            file_name="Chest_XRay_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="
        background: #eaf2fb;
        border: 1px solid #d7e4f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
    ">
        <strong style="color:#17365d;">⚕️ Medical Disclaimer</strong>
        <p style="color:#40536b; margin:0.5rem 0 0 0;">
            This application is an educational project and is not a substitute
            for professional medical advice, diagnosis or treatment.
            All predictions should be reviewed by a qualified healthcare professional.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
