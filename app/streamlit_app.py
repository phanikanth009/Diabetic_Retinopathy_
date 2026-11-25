
import os
import requests
import pandas as pd
import streamlit as st
from PIL import Image

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RETINA AI | Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="wide"
)

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0B1220;
    color: #F8FAFC;
}

h1, h2, h3 {
    color: #F8FAFC;
}

.subtitle {
    color: #94A3B8;
    font-size: 17px;
}

.result-card {
    background-color: #172438;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #24536A;
    text-align: center;
}

.result-label {
    color: #2DD4BF;
    font-size: 15px;
    font-weight: bold;
}

.result-value {
    color: #FFFFFF;
    font-size: 30px;
    font-weight: bold;
}

.disclaimer {
    background-color: #3B2F1B;
    color: #FDE68A;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("👁️ RETINA AI")

st.markdown(
    '<p class="subtitle">'
    'Diabetic Retinopathy Detection & Five-Level '
    'Severity Classification Using Deep Learning'
    '</p>',
    unsafe_allow_html=True
)

st.divider()

# --------------------------------------------------
# PROJECT INTRODUCTION
# --------------------------------------------------

st.subheader("About RETINA AI")

st.write(
    "RETINA AI is an academic deep learning project "
    "that analyzes retinal fundus images and predicts "
    "one of five diabetic retinopathy severity classes."
)

# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.subheader("Upload Retinal Image")

uploaded_file = st.file_uploader(
    "Choose a retinal fundus image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(
            image,
            caption="Uploaded Retinal Image",
            width="stretch"
        )

    with col2:
        st.markdown("### Image Information")

        st.write("Filename:", uploaded_file.name)
        st.write("Image dimensions:", image.size)
        st.write("Image format:", uploaded_file.type)

        predict_button = st.button(
            "🔍 Analyze Retinal Image",
            type="primary",
            width="stretch"
        )

    # --------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------

    if predict_button:

        with st.spinner(
            "RETINA AI is analyzing the retinal image..."
        ):

            try:
                uploaded_file.seek(0)

                response = requests.post(
                    f"{API_URL}/predict",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type
                        )
                    },
                    timeout=120
                )

                response.raise_for_status()
                result = response.json()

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
                                {result["predicted_class"]}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with result_col2:
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-label">
                                MODEL CONFIDENCE
                            </div>
                            <div class="result-value">
                                {result["confidence"]:.2f}%
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                # ------------------------------------------
                # PROBABILITY DISTRIBUTION
                # ------------------------------------------

                st.subheader("Class Probability Distribution")

                probability_df = pd.DataFrame({
                    "Severity Class": list(
                        result["probabilities"].keys()
                    ),
                    "Probability (%)": list(
                        result["probabilities"].values()
                    )
                })

                st.bar_chart(
                    probability_df.set_index("Severity Class")
                )

                st.dataframe(
                    probability_df,
                    width="stretch",
                    hide_index=True
                )

                st.warning(result["disclaimer"])

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to the RETINA AI API. "
                    "Please ensure the FastAPI server is running."
                )

            except requests.exceptions.RequestException as error:
                st.error(f"API request failed: {error}")

            except Exception as error:
                st.error(f"Prediction failed: {error}")

else:
    st.info(
        "Please upload a retinal fundus image "
        "to begin the analysis."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#94A3B8;">
        <b>RETINA AI</b><br>
        Deep Learning Academic Capstone Project<br>
        Research Prototype | Not for Clinical Diagnosis
    </div>
    """,
    unsafe_allow_html=True
)
