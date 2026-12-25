

import streamlit as st
import requests
import base64

from PIL import Image
from io import BytesIO

# ---------------- CONFIGURATION ----------------

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Tomato AI | Disease Detection",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
    .stApp {
        background-color: #101B17;
        color: #F5F7F5;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #E9F5EC;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #A9C3B2;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .result-card {
        background: #1D3027;
        border: 1px solid #365B45;
        border-radius: 14px;
        padding: 22px;
        margin: 12px 0;
    }

    .result-label {
        color: #A9C3B2;
        font-size: 14px;
    }

    .result-value {
        color: #8BE0A7;
        font-size: 27px;
        font-weight: bold;
    }

    .section-title {
        color: #E9F5EC;
        font-size: 23px;
        font-weight: 700;
        margin-top: 20px;
    }

    .stButton > button {
        background-color: #26945B;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 12px 25px;
        font-weight: 600;
        width: 100%;
    }

    .stButton > button:hover {
        background-color: #1D7547;
        color: white;
    }

    [data-testid="stSidebar"] {
        background-color: #172820;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- DISEASE INFORMATION ----------------

DISEASE_INFO = {
    "Tomato___Bacterial_spot":
        "Bacterial spot is commonly associated with small, dark lesions on leaves and other plant parts.",

    "Tomato___Early_blight":
        "Early blight can produce brown leaf spots, often with concentric ring patterns.",

    "Tomato___Late_blight":
        "Late blight can cause irregular, water-soaked-looking lesions that may spread rapidly.",

    "Tomato___Leaf_Mold":
        "Leaf mold is commonly associated with yellowish patches on the upper leaf surface and mold growth underneath.",

    "Tomato___Septoria_leaf_spot":
        "Septoria leaf spot often produces numerous small, circular spots with darker margins.",

    "Tomato___Spider_mites Two-spotted_spider_mite":
        "Spider mite damage can appear as fine yellow stippling or speckling on leaves.",

    "Tomato___Target_Spot":
        "Target spot can produce brown lesions with concentric patterns on affected leaves.",

    "Tomato___Tomato_Yellow_Leaf_Curl_Virus":
        "Tomato yellow leaf curl virus is commonly associated with yellowing, curling leaves and stunted growth.",

    "Tomato___Tomato_mosaic_virus":
        "Tomato mosaic virus can cause mottled or mosaic-like patterns on leaves.",

    "Tomato___healthy":
        "The model classified this image as healthy based on the visual patterns it learned."
}


def clean_name(name):
    return name.replace("Tomato___", "").replace("_", " ")


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("🍅 Tomato AI")

    st.write("AI-powered tomato leaf analysis")

    st.divider()

    st.subheader("Project Information")

    st.write("**Model:** ResNet50")

    st.write("**Classes:** 10")

    st.write("**Explainability:** Grad-CAM")

    st.write("**Backend:** FastAPI")

    st.write("**Frontend:** Streamlit")

    st.divider()

    st.caption(
        "Educational prototype. Predictions should not "
        "replace expert agricultural diagnosis."
    )

    try:
        health = requests.get(
            f"{API_URL}/health",
            timeout=3
        )

        if health.status_code == 200:
            st.success("Prediction API connected")
        else:
            st.error("Prediction API unavailable")

    except requests.exceptions.RequestException:
        st.error("Cannot connect to prediction API")


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">🍅 Tomato Leaf Disease Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent disease classification with Deep Learning and Explainable AI.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- IMAGE UPLOAD ----------------

st.markdown(
    '<div class="section-title">Upload Your Leaf Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a tomato leaf image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Upload a clear image with the leaf visible."
)

if uploaded_file is not None:

    original_image = Image.open(uploaded_file).convert("RGB")

    st.image(
        original_image,
        caption="Uploaded tomato leaf",
        width=400
    )

    if st.button("🔍 Analyze Leaf"):

        with st.spinner("AI is analyzing your image..."):

            try:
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

                # ---------------- RESULTS ----------------

                st.divider()

                st.markdown(
                    '<div class="section-title">Prediction Results</div>',
                    unsafe_allow_html=True
                )

                predicted_disease = result["predicted_disease"]
                confidence = float(result["confidence"])

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">Predicted Class</div>
                        <div class="result-value">
                            {clean_name(predicted_disease)}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                metric_col1, metric_col2 = st.columns(2)

                with metric_col1:
                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                with metric_col2:
                    st.metric(
                        "Classes Analyzed",
                        "10"
                    )

                st.progress(
                    max(0.0, min(confidence / 100, 1.0))
                )

                if confidence < 70:
                    st.warning(
                        "The model has relatively low confidence. "
                        "Try a clearer image with the leaf fully visible. "
                        "Consider expert verification."
                    )
                else:
                    st.info(
                        "The model produced a relatively high-confidence "
                        "prediction. This is not a guarantee of correctness."
                    )

                # ---------------- TOP 3 ----------------

                st.markdown(
                    '<div class="section-title">Top 3 Predictions</div>',
                    unsafe_allow_html=True
                )

                for item in result["top_3_predictions"]:

                    disease = clean_name(item["disease"])
                    score = float(item["confidence"])

                    st.write(
                        f"**{disease} — {score:.2f}%**"
                    )

                    st.progress(
                        max(0.0, min(score / 100, 1.0))
                    )

                # ---------------- DISEASE INFORMATION ----------------

                st.markdown(
                    '<div class="section-title">About This Prediction</div>',
                    unsafe_allow_html=True
                )

                description = DISEASE_INFO.get(
                    predicted_disease,
                    "No additional information available."
                )

                st.info(description)

                # ---------------- GRAD-CAM ----------------

                st.divider()

                st.markdown(
                    '<div class="section-title">Explainable AI — Grad-CAM</div>',
                    unsafe_allow_html=True
                )

                st.write(
                    "Compare the original image with the regions "
                    "that influenced the model's prediction."
                )

                gradcam_bytes = base64.b64decode(
                    result["gradcam_base64"]
                )

                gradcam_image = Image.open(
                    BytesIO(gradcam_bytes)
                ).convert("RGB")

                col1, col2 = st.columns(2)

                with col1:
                    st.image(
                        original_image,
                        caption="Original Image",
                        use_container_width=True
                    )

                with col2:
                    st.image(
                        gradcam_image,
                        caption="Grad-CAM Visualization",
                        use_container_width=True
                    )

                st.caption(
                    "Grad-CAM highlights image regions influencing "
                    "the prediction. It does not prove that the model "
                    "has identified the biological cause of a disease."
                )

                # ---------------- DISCLAIMER ----------------

                st.divider()

                st.warning(
                    "Disclaimer: This application is an educational "
                    "AI prototype, not a certified agricultural "
                    "diagnostic system. Verify important decisions "
                    "with a qualified agricultural expert."
                )

            except requests.exceptions.RequestException as error:

                st.error(f"API connection error: {error}")

            except Exception as error:

                st.error(f"Analysis failed: {error}")

else:
    st.info(
        "Upload a tomato leaf image to begin the analysis."
    )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Tomato Leaf Disease Detection | ResNet50 + Grad-CAM | "
    "Deep Learning Project"
)
