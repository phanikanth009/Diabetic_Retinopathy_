
import os
import base64
import html
from io import BytesIO

import requests
import pandas as pd
import streamlit as st
from PIL import Image


from src.auth.database import (
    initialize_database,
    create_user,
    authenticate_user,
    save_detection,
    get_user_detections,
    update_detection_report_id,
)


from src.reporting.pdf_report import generate_result_report


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="RETINA AI | Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="wide",
)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


# ==================================================
# DATABASE INITIALIZATION
# ==================================================

initialize_database()


# ==================================================
# SESSION INITIALIZATION
# ==================================================

if "authenticated_user" not in st.session_state:
    st.session_state["authenticated_user"] = None

if "retina_theme" not in st.session_state:
    st.session_state["retina_theme"] = "Dark"


# ==================================================
# THEME CONFIGURATION
# ==================================================

theme_colors = {
    "Dark": {
        "background": "#0B1220",
        "sidebar": "#111827",
        "text": "#F8FAFC",
        "subtitle": "#94A3B8",
        "card": "#172438",
        "border": "#334155",
        "label": "#2DD4BF",
        "value": "#FFFFFF",
        "button": "#0F766E",
        "button_hover": "#115E59",
        "button_text": "#FFFFFF",
        "input": "#172438",
        "input_text": "#F8FAFC",
        "alert": "#172438",
        "alert_text": "#F8FAFC",
        "disclaimer_bg": "#3B2F1B",
        "disclaimer_text": "#FDE68A",
    },
    "Light": {
        "background": "#F8FAFC",
        "sidebar": "#FFFFFF",
        "text": "#1E293B",
        "subtitle": "#64748B",
        "card": "#FFFFFF",
        "border": "#E2E8F0",
        "label": "#0F766E",
        "value": "#0F172A",
        "button": "#2563EB",
        "button_hover": "#1D4ED8",
        "button_text": "#FFFFFF",
        "input": "#FFFFFF",
        "input_text": "#1E293B",
        "alert": "#EFF6FF",
        "alert_text": "#1E40AF",
        "disclaimer_bg": "#EFF6FF",
        "disclaimer_text": "#1E40AF",
    },
}

colors = theme_colors[st.session_state["retina_theme"]]


# ==================================================
# THEME-AWARE CUSTOM STYLING
# ==================================================

st.markdown(
    f"""
    <style>

    /* Main application */

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {{
        background-color: {colors["background"]} !important;
        color: {colors["text"]} !important;
    }}

    [data-testid="stMainBlockContainer"] {{
        background-color: {colors["background"]} !important;
        color: {colors["text"]} !important;
    }}

    [data-testid="stHeader"] {{
        background-color: {colors["background"]} !important;
    }}

    .main .block-container {{
        color: {colors["text"]} !important;
    }}

    h1, h2, h3, h4, h5, h6 {{
        color: {colors["text"]} !important;
    }}

    p, label, .stMarkdown {{
        color: {colors["text"]};
    }}

    .subtitle {{
        color: {colors["subtitle"]} !important;
        font-size: 17px;
    }}

    /* Sidebar */

    section[data-testid="stSidebar"] {{
        background-color: {colors["sidebar"]} !important;
        border-right: 1px solid {colors["border"]} !important;
    }}

    section[data-testid="stSidebar"] > div {{
        background-color: {colors["sidebar"]} !important;
    }}

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
        color: {colors["text"]} !important;
    }}

    /* Sidebar selectbox */

    section[data-testid="stSidebar"] [data-baseweb="select"] {{
        background-color: {colors["card"]} !important;
        border: 1px solid {colors["border"]} !important;
        border-radius: 8px !important;
    }}

    section[data-testid="stSidebar"] [data-baseweb="select"] * {{
        color: {colors["text"]} !important;
    }}

    /* Dropdown menu */

    [data-baseweb="popover"],
    [data-baseweb="menu"] {{
        background-color: {colors["card"]} !important;
    }}

    [data-baseweb="menu"] *,
    [role="option"] {{
        color: {colors["text"]} !important;
    }}

    /* Main buttons */

    .stButton > button,
    .stDownloadButton > button {{
        background-color: {colors["button"]} !important;
        color: {colors["button_text"]} !important;
        border: 1px solid {colors["button"]} !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
        transition: background-color 0.2s ease;
    }}

    .stButton > button:hover,
    .stDownloadButton > button:hover {{
        background-color: {colors["button_hover"]} !important;
        border-color: {colors["button_hover"]} !important;
        color: #FFFFFF !important;
    }}

    .stButton > button:focus,
    .stDownloadButton > button:focus {{
        outline: 2px solid {colors["label"]} !important;
        outline-offset: 2px !important;
    }}

    /* Sidebar buttons */

    section[data-testid="stSidebar"] .stButton > button {{
        background-color: {colors["button"]} !important;
        color: {colors["button_text"]} !important;
        border: 1px solid {colors["button"]} !important;
        border-radius: 9px !important;
    }}

    section[data-testid="stSidebar"] .stButton > button:hover {{
        background-color: {colors["button_hover"]} !important;
        color: #FFFFFF !important;
    }}

    /* Result cards */

    .result-card {{
        background-color: {colors["card"]};
        padding: 25px;
        border-radius: 15px;
        border: 1px solid {colors["border"]};
        text-align: center;
    }}

    .result-label {{
        color: {colors["label"]};
        font-size: 15px;
        font-weight: bold;
    }}

    .result-value {{
        color: {colors["value"]};
        font-size: 30px;
        font-weight: bold;
    }}

    /* Existing theme-aware disclaimer */

    .disclaimer {{
        background-color: {colors["disclaimer_bg"]};
        color: {colors["disclaimer_text"]};
        padding: 15px;
        border-radius: 10px;
    }}

    /* Fixed white text notices - same in both themes */

    .fixed-white-notice {{
        color: #FFFFFF !important;
        padding: 12px 16px;
        border-radius: 10px;
        font-weight: 600;
        margin: 8px 0;
    }}

    .fixed-white-notice,
    .fixed-white-notice * {{
        color: #FFFFFF !important;
    }}

    /* Prediction success message */

    .success-notice {{
        background-color: #166534 !important;
        border: 1px solid #15803D !important;
    }}

    /* Academic research disclaimer */

    .disclaimer-notice {{
        background-color: #334155 !important;
        border: 1px solid #475569 !important;
    }}

    /* Sidebar welcome message */

    .welcome-banner {{
        background-color: #1E293B !important;
        color: #FFFFFF !important;
        padding: 12px;
        border-radius: 10px;
        font-weight: 600;
        margin: 8px 0;
    }}

    .welcome-banner,
    .welcome-banner * {{
        color: #FFFFFF !important;
    }}

    /* Tabs */

    .stTabs [data-baseweb="tab"] {{
        color: {colors["text"]} !important;
    }}

    .stTabs [data-baseweb="tab"]:hover {{
        color: {colors["label"]} !important;
    }}

    .stTabs [data-baseweb="tab-highlight"] {{
        background-color: {colors["button"]} !important;
    }}

    /* File uploader */

    [data-testid="stFileUploader"] {{
        background-color: {colors["card"]} !important;
        border: 1px solid {colors["border"]} !important;
        border-radius: 12px !important;
        padding: 14px !important;
    }}

    [data-testid="stFileUploaderDropzone"] {{
        background-color: {colors["card"]} !important;
        border: 1px dashed {colors["border"]} !important;
        border-radius: 10px !important;
        opacity: 1 !important;
    }}

    [data-testid="stFileUploaderDropzone"]:hover {{
        border-color: {colors["button"]} !important;
    }}

    [data-testid="stFileUploaderDropzoneInstructions"],
    [data-testid="stFileUploaderDropzoneInstructions"] *,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small {{
        color: {colors["text"]} !important;
        opacity: 1 !important;
    }}

    [data-testid="stFileUploaderDropzoneInstructions"] small {{
        color: {colors["subtitle"]} !important;
        opacity: 1 !important;
    }}

    [data-testid="stFileUploader"] button {{
        background-color: {colors["button"]} !important;
        color: #FFFFFF !important;
        border: 1px solid {colors["button"]} !important;
        border-radius: 8px !important;
        opacity: 1 !important;
    }}

    [data-testid="stFileUploader"] button:hover {{
        background-color: {colors["button_hover"]} !important;
        color: #FFFFFF !important;
        border-color: {colors["button_hover"]} !important;
    }}

    [data-testid="stFileUploader"] button *,
    [data-testid="stFileUploader"] button span {{
        color: #FFFFFF !important;
    }}

    [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploaderFile"] *,
    [data-testid="stFileUploaderFileName"],
    [data-testid="stFileUploaderFileName"] *,
    [data-testid="stFileUploaderFileData"],
    [data-testid="stFileUploaderFileData"] * {{
        background-color: {colors["card"]} !important;
        color: {colors["text"]} !important;
        opacity: 1 !important;
    }}

    [data-testid="stFileUploader"] [data-testid="stMarkdownContainer"],
    [data-testid="stFileUploader"] [data-testid="stMarkdownContainer"] *,
    [data-testid="stFileUploader"] p,
    [data-testid="stFileUploader"] span {{
        color: {colors["text"]} !important;
        opacity: 1 !important;
    }}

    [data-testid="stFileUploader"] section {{
        background-color: {colors["card"]} !important;
        border-color: {colors["border"]} !important;
    }}

    [data-testid="stFileUploader"] button[kind="icon"] {{
        background-color: transparent !important;
        color: {colors["text"]} !important;
        border: none !important;
    }}

    [data-testid="stFileUploader"] button[kind="icon"] svg {{
        color: {colors["text"]} !important;
        fill: {colors["text"]} !important;
    }}

    /* Information and alert messages */

    [data-testid="stAlert"] {{
        background: {colors["alert"]} !important;
        border: 1px solid {colors["border"]} !important;
        border-radius: 12px !important;
        color: {colors["alert_text"]} !important;
    }}

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div {{
        color: {colors["alert_text"]} !important;
    }}

    /* Input fields */

    .stTextInput input,
    .stTextArea textarea {{
        background-color: {colors["input"]} !important;
        color: {colors["input_text"]} !important;
        border: 1px solid {colors["border"]} !important;
        border-radius: 8px !important;
    }}

    .stTextInput input::placeholder {{
        color: {colors["subtitle"]} !important;
    }}

    /* Dataframes */

    [data-testid="stDataFrame"] {{
        border: 1px solid {colors["border"]} !important;
        border-radius: 8px !important;
    }}

    /* Expanders */

    [data-testid="stExpander"] {{
        background-color: {colors["card"]} !important;
        border: 1px solid {colors["border"]} !important;
        border-radius: 10px !important;
    }}

    /* Dividers */

    hr {{
        border-color: {colors["border"]} !important;
    }}

    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# SESSION CLEANUP
# ==================================================

def clear_analysis_session():

    keys = [
        "retina_prediction",
        "retina_image_bytes",
        "retina_filename",
        "retina_content_type",
        "retina_gradcam",
        "retina_last_detection_id",
        "retina_pdf_report",
        "retina_report_tracking_status",
    ]

    for key in keys:
        st.session_state.pop(key, None)


# ==================================================
# PDF REPORT ID TRACKING
# ==================================================

def save_report_id_to_history(user_id, detection_id, report_id):

    if detection_id is None:
        return

    updated = update_detection_report_id(
        user_id,
        detection_id,
        report_id,
    )

    st.session_state["retina_report_tracking_status"] = updated


# ==================================================
# AUTHENTICATION
# ==================================================

def render_authentication():

    st.title("👁️ RETINA AI")
    st.subheader("Secure Account Access")

    st.write(
        "Log in to your account or register to access "
        "the diabetic retinopathy detection platform."
    )

    login_tab, register_tab = st.tabs(
        ["🔐 Login", "📝 Create Account"]
    )

    # LOGIN

    with login_tab:

        with st.form("login_form"):

            email = st.text_input(
                "Email Address",
                key="login_email",
            )

            password = st.text_input(
                "Password",
                type="password",
                key="login_password",
            )

            submitted = st.form_submit_button(
                "Login",
                type="primary",
                width="stretch",
            )

        if submitted:

            if not email.strip() or not password:

                st.error("Enter your email and password.")

            else:

                try:

                    user = authenticate_user(email, password)

                    if user is not None:

                        st.session_state["authenticated_user"] = user

                        clear_analysis_session()

                        st.success("Login successful!")
                        st.rerun()

                    else:

                        st.error(
                            "Invalid email address or password."
                        )

                except Exception:

                    st.error(
                        "Login could not be completed. "
                        "Please try again."
                    )

    # REGISTRATION

    with register_tab:

        with st.form("register_form"):

            name = st.text_input("Full Name")

            email = st.text_input(
                "Email Address",
                key="register_email",
            )

            password = st.text_input(
                "Create Password",
                type="password",
                key="register_password",
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password",
                key="confirm_password",
            )

            st.caption(
                "Use a password containing at least 8 characters."
            )

            submitted = st.form_submit_button(
                "Create Account",
                type="primary",
                width="stretch",
            )

        if submitted:

            if password != confirm_password:

                st.error("Passwords do not match.")

            else:

                try:

                    create_user(
                        name,
                        email,
                        password,
                    )

                    st.success(
                        "Account created successfully! "
                        "You can now log in."
                    )

                except ValueError as error:

                    st.error(str(error))

                except Exception:

                    st.error(
                        "Registration failed. Please try again."
                    )


# ==================================================
# AUTHENTICATION GATE
# ==================================================

if st.session_state["authenticated_user"] is None:

    render_authentication()

    st.stop()


# ==================================================
# AUTHENTICATED USER
# ==================================================

current_user = st.session_state["authenticated_user"]

with st.sidebar:

    st.title("👁️ RETINA AI")

    st.markdown(
        f'<div class="welcome-banner">'
        f'Welcome, {html.escape(str(current_user["name"]))}'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.caption(current_user["email"])

    st.divider()

    st.subheader("🎨 Appearance")

    st.selectbox(
        "Choose Theme",
        options=["Dark", "Light"],
        key="retina_theme",
        format_func=lambda theme: (
            "🌙 Dark Mode" if theme == "Dark"
            else "☀️ Light Mode"
        ),
    )

    st.divider()

    if st.button(
        "🚪 Logout",
        width="stretch",
    ):

        clear_analysis_session()

        st.session_state["authenticated_user"] = None

        st.rerun()


# ==================================================
# APPLICATION HEADER
# ==================================================

st.title("👁️ RETINA AI")

st.markdown(
    '<p class="subtitle">'
    'Diabetic Retinopathy Detection & Five-Level '
    'Severity Classification Using Deep Learning'
    '</p>',
    unsafe_allow_html=True,
)

st.divider()


# ==================================================
# APPLICATION NAVIGATION
# ==================================================

analysis_tab, history_tab = st.tabs(
    ["🔬 Image Analysis", "📊 Detection History"]
)


# ==================================================
# IMAGE ANALYSIS
# ==================================================

with analysis_tab:

    st.subheader("About RETINA AI")

    st.write(
        "RETINA AI is an academic deep learning project "
        "that analyzes retinal fundus images and predicts "
        "one of five diabetic retinopathy severity classes. "
        "It also provides Grad-CAM visual explanations of "
        "the image regions influencing the model prediction."
    )

    st.divider()

    st.subheader("Upload Retinal Image")

    uploaded_file = st.file_uploader(
        "Choose a retinal fundus image",
        type=["png", "jpg", "jpeg"],
        key="retina_upload",
    )

    if uploaded_file is not None:

        try:

            image_bytes = uploaded_file.getvalue()

            image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    image,
                    caption="Uploaded Retinal Image",
                    width="stretch",
                )

            with col2:

                st.markdown("### Image Information")

                st.write("Filename:", uploaded_file.name)
                st.write("Image dimensions:", image.size)
                st.write("Image format:", uploaded_file.type)

                predict_button = st.button(
                    "🔍 Analyze Retinal Image",
                    type="primary",
                    width="stretch",
                )

            # MODEL PREDICTION

            if predict_button:

                try:

                    with st.spinner(
                        "RETINA AI is analyzing the retinal image..."
                    ):

                        response = requests.post(
                            f"{API_URL}/predict",
                            files={
                                "file": (
                                    uploaded_file.name,
                                    image_bytes,
                                    uploaded_file.type,
                                )
                            },
                            timeout=120,
                        )

                        response.raise_for_status()

                        result = response.json()

                    st.session_state["retina_prediction"] = result
                    st.session_state["retina_image_bytes"] = image_bytes
                    st.session_state["retina_filename"] = uploaded_file.name
                    st.session_state["retina_content_type"] = uploaded_file.type

                    st.session_state.pop(
                        "retina_gradcam",
                        None,
                    )

                    # ADDITION: CLEAR OLD PDF REPORT FOR NEW PREDICTION

                    st.session_state.pop(
                        "retina_pdf_report",
                        None,
                    )

                    # SAVE USER-SPECIFIC DETECTION

                    try:

                        detection_id = save_detection(
                            user_id=current_user["id"],
                            filename=uploaded_file.name,
                            predicted_class=result["predicted_class"],
                            confidence=result["confidence"],
                            probabilities=result["probabilities"],
                        )

                        st.session_state["retina_last_detection_id"] = (
                            detection_id
                        )

                        st.markdown(
                            '<div class="fixed-white-notice success-notice">'
                            'Prediction completed and saved to your history.'
                            '</div>',
                            unsafe_allow_html=True,
                        )

                    except Exception as error:

                        st.warning(
                            "Prediction completed, but its history "
                            "could not be saved."
                        )

                        st.error(str(error))

                except requests.exceptions.ConnectionError:

                    st.error(
                        "Cannot connect to the RETINA AI API. "
                        "Please ensure the FastAPI server is running."
                    )

                except requests.exceptions.RequestException as error:

                    st.error(f"API request failed: {error}")

                except Exception as error:

                    st.error(f"Prediction failed: {error}")

            # DISPLAY PREDICTION RESULTS

            prediction = st.session_state.get(
                "retina_prediction"
            )

            if (
                prediction is not None
                and st.session_state.get("retina_filename")
                == uploaded_file.name
                and st.session_state.get("retina_image_bytes")
                == image_bytes
            ):

                st.divider()

                st.subheader("Prediction Results")

                result_col1, result_col2 = st.columns(2)

                with result_col1:

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-label">
                                PREDICTED SEVERITY
                            </div>
                            <div class="result-value">
                                {html.escape(str(prediction["predicted_class"]))}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with result_col2:

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-label">
                                MODEL CONFIDENCE
                            </div>
                            <div class="result-value">
                                {prediction["confidence"]:.2f}%
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # PROBABILITY DISTRIBUTION

                st.subheader("Class Probability Distribution")

                probability_df = pd.DataFrame({
                    "Severity Class": list(
                        prediction["probabilities"].keys()
                    ),
                    "Probability (%)": list(
                        prediction["probabilities"].values()
                    ),
                })

                st.bar_chart(
                    probability_df.set_index("Severity Class")
                )

                st.dataframe(
                    probability_df,
                    width="stretch",
                    hide_index=True,
                )

                prediction_disclaimer = prediction.get("disclaimer") or (
                    "Academic research prototype only; "
                    "not validated for clinical diagnosis."
                )

                st.markdown(
                    '<div class="fixed-white-notice disclaimer-notice">'
                    f'{html.escape(str(prediction_disclaimer))}'
                    '</div>',
                    unsafe_allow_html=True,
                )

                # GRAD-CAM EXPLANATION

                st.divider()

                st.subheader("Grad-CAM Visual Explanation")

                st.write(
                    "Generate a visual explanation showing the "
                    "image regions that influenced the model's prediction."
                )

                explain_button = st.button(
                    "Generate Grad-CAM Explanation",
                    type="secondary",
                    width="stretch",
                )

                if explain_button:

                    try:

                        with st.spinner(
                            "Generating Grad-CAM heatmap and overlay..."
                        ):

                            explain_response = requests.post(
                                f"{API_URL}/explain",
                                files={
                                    "file": (
                                        st.session_state["retina_filename"],
                                        st.session_state["retina_image_bytes"],
                                        st.session_state["retina_content_type"],
                                    )
                                },
                                timeout=180,
                            )

                            explain_response.raise_for_status()

                            explanation = explain_response.json()

                            st.session_state["retina_gradcam"] = explanation

                            # ADDITION: INVALIDATE PDF WITHOUT GRAD-CAM

                            st.session_state.pop(
                                "retina_pdf_report",
                                None,
                            )

                    except requests.exceptions.ConnectionError:

                        st.error(
                            "Cannot connect to the RETINA AI API."
                        )

                    except requests.exceptions.RequestException as error:

                        st.error(
                            f"Grad-CAM API request failed: {error}"
                        )

                    except Exception as error:

                        st.error(
                            f"Grad-CAM generation failed: {error}"
                        )

                # PDF RESULT REPORT

                st.divider()

                st.subheader("Download Analysis Report")

                try:

                    explanation_for_report = st.session_state.get(
                        "retina_gradcam"
                    )

                    heatmap_bytes = None
                    overlay_bytes = None

                    if explanation_for_report is not None:

                        gradcam_report_data = (
                            explanation_for_report["gradcam"]
                        )

                        heatmap_bytes = base64.b64decode(
                            gradcam_report_data[
                                "heatmap_png_base64"
                            ]
                        )

                        overlay_bytes = base64.b64decode(
                            gradcam_report_data[
                                "overlay_png_base64"
                            ]
                        )

                    # ADDITION: STABLE REPORT CACHE

                    detection_id = st.session_state.get(
                        "retina_last_detection_id"
                    )

                    report_cache_key = (
                        detection_id,
                        explanation_for_report is not None,
                    )

                    cached_report = st.session_state.get(
                        "retina_pdf_report"
                    )

                    if (
                        cached_report is None
                        or cached_report["key"] != report_cache_key
                    ):

                        pdf_bytes, report_id, generated_at = (
                            generate_result_report(
                                prediction=prediction,
                                original_image_bytes=st.session_state[
                                    "retina_image_bytes"
                                ],
                                filename=st.session_state[
                                    "retina_filename"
                                ],
                                heatmap_bytes=heatmap_bytes,
                                overlay_bytes=overlay_bytes,
                            )
                        )

                        st.session_state["retina_pdf_report"] = {
                            "key": report_cache_key,
                            "pdf_bytes": pdf_bytes,
                            "report_id": report_id,
                            "generated_at": generated_at,
                        }

                    # REUSE THE SAME REPORT UNTIL A NEW ONE IS GENERATED

                    cached_report = st.session_state[
                        "retina_pdf_report"
                    ]

                    pdf_bytes = cached_report["pdf_bytes"]
                    report_id = cached_report["report_id"]
                    generated_at = cached_report["generated_at"]

                    # ADDITION: SAVE REPORT ID WHEN PDF IS DOWNLOADED

                    download_arguments = {
                        "label": "📄 Download Result Report (PDF)",
                        "data": pdf_bytes,
                        "file_name": f"RETINA_AI_Report_{report_id}.pdf",
                        "mime": "application/pdf",
                        "type": "primary",
                        "width": "stretch",
                    }

                    if detection_id is not None:

                        download_arguments["on_click"] = (
                            save_report_id_to_history
                        )

                        download_arguments["args"] = (
                            current_user["id"],
                            detection_id,
                            report_id,
                        )

                    st.download_button(
                        **download_arguments
                    )

                    st.caption(
                        f"Report ID: {report_id} | "
                        f"Generated: "
                        f"{generated_at.strftime('%d-%m-%Y %I:%M:%S %p %Z')}"
                    )

                    # SHOW TRACKING FAILURE ONLY IF DATABASE UPDATE FAILED

                    tracking_status = st.session_state.pop(
                        "retina_report_tracking_status",
                        None,
                    )

                    if tracking_status is False:

                        st.warning(
                            "The PDF was downloaded, but its Report ID "
                            "could not be saved to detection history."
                        )

                except Exception as error:

                    st.error(
                        f"Could not generate PDF report: {error}"
                    )

                # DISPLAY GRAD-CAM RESULTS

                explanation = st.session_state.get(
                    "retina_gradcam"
                )

                if explanation is not None:

                    try:

                        gradcam_data = explanation["gradcam"]

                        heatmap_image = Image.open(
                            BytesIO(
                                base64.b64decode(
                                    gradcam_data[
                                        "heatmap_png_base64"
                                    ]
                                )
                            )
                        ).convert("RGB")

                        overlay_image = Image.open(
                            BytesIO(
                                base64.b64decode(
                                    gradcam_data[
                                        "overlay_png_base64"
                                    ]
                                )
                            )
                        ).convert("RGB")

                        st.markdown("### Visual Explanation")

                        grad_col1, grad_col2, grad_col3 = (
                            st.columns(3)
                        )

                        with grad_col1:

                            st.image(
                                image,
                                caption="Original Retinal Image",
                                width="stretch",
                            )

                        with grad_col2:

                            st.image(
                                heatmap_image,
                                caption="Grad-CAM Heatmap",
                                width="stretch",
                            )

                        with grad_col3:

                            st.image(
                                overlay_image,
                                caption="Grad-CAM Overlay",
                                width="stretch",
                            )

                        # WHITE GRAD-CAM DISCLAIMER

                        gradcam_disclaimer = explanation.get(
                            "disclaimer"
                        ) or (
                            "Grad-CAM visualizes image regions influencing "
                            "the model's prediction. It does not confirm "
                            "lesions or establish a clinical diagnosis. "
                            "Academic research prototype only; not "
                            "validated for clinical diagnosis."
                        )

                        st.markdown(
                            '<div class="fixed-white-notice disclaimer-notice">'
                            f'{html.escape(str(gradcam_disclaimer))}'
                            '</div>',
                            unsafe_allow_html=True,
                        )

                    except Exception as error:

                        st.error(
                            f"Could not display Grad-CAM images: {error}"
                        )

        except Exception as error:

            st.error(
                f"Could not process the uploaded image: {error}"
            )

    else:

        st.info(
            "Please upload a retinal fundus image "
            "to begin the analysis."
        )


# ==================================================
# USER-SPECIFIC DETECTION HISTORY
# ==================================================

with history_tab:

    st.subheader("📊 Your Detection History")

    st.write(
        "View your previous retinal image analyses "
        "saved under your account."
    )

    try:

        history = get_user_detections(
            user_id=current_user["id"],
            limit=100,
        )

        if not history:

            st.info(
                "You have not performed any analyses yet."
            )

        else:

            st.metric(
                "Total Saved Analyses",
                len(history),
            )

            history_df = pd.DataFrame([
                {
                    "Date (UTC)": record["created_at"],
                    "Image": record["filename"],
                    "Predicted Severity": record["predicted_class"],
                    "Confidence (%)": round(
                        record["confidence"], 2
                    ),
                    "Report ID": record["report_id"] or "Not generated",
                }
                for record in history
            ])

            st.dataframe(
                history_df,
                width="stretch",
                hide_index=True,
            )

            st.caption(
                "History is limited to the latest 100 records. "
                "Timestamps are stored in UTC."
            )

            with st.expander(
                "View saved prediction probabilities"
            ):

                for record in history:

                    st.markdown(
                        f"**{record['filename']} — "
                        f"{record['predicted_class']}**"
                    )

                    probability_df = pd.DataFrame({
                        "Severity Class": list(
                            record["probabilities"].keys()
                        ),
                        "Probability (%)": list(
                            record["probabilities"].values()
                        ),
                    })

                    st.dataframe(
                        probability_df,
                        width="stretch",
                        hide_index=True,
                    )

                    st.divider()

    except Exception as error:

        st.error(
            f"Could not load your detection history: {error}"
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#94A3B8;">
        <b>RETINA AI</b><br>
        Deep Learning Academic Capstone Project<br>
        Research Prototype | Not for Clinical Diagnosis
    </div>
    """,
    unsafe_allow_html=True,
)
