# Streamlit web application.
import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from utils.preprocessor import validate_and_preprocess_image

st.set_page_config(
    page_title="Handwritten Digit Recognition (CNN)",
    page_icon="🔢",
    layout="centered"
)

MODEL_PATH = "models/digit_cnn_model.keras"
CONFIDENCE_THRESHOLD = 0.85  # Minimum confidence required to accept as a digit
MAX_ENTROPY_THRESHOLD = 0.65  # Maximum prediction uncertainty allowed


@st.cache_resource
def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)


def calculate_entropy(probs: np.ndarray) -> float:
    """Computes Shannon entropy to measure prediction uncertainty."""
    probs = np.clip(probs, 1e-10, 1.0)
    return float(-np.sum(probs * np.log(probs)))


st.title("🔢 Handwritten Digit Recognition System")
st.markdown(
    "Upload a handwritten digit image (**0–9**). "
    "Non-digit images (objects, text, blank pages, or photos) are automatically rejected."
)

model = load_trained_model()
if model is None:
    st.error("Trained model not found! Run `python train.py` first to train and save the CNN.")
    st.stop()

with st.sidebar:
    st.header("Rejection Controls")
    conf_thresh = st.slider(
        "Confidence Threshold (%)", min_value=50, max_value=99, value=85, step=1
    ) / 100.0
    st.info(
        "**How Non-Digits Are Rejected:**\n"
        "1. **OpenCV Filter:** Rejects colorful scenes, blank images, and multi-object clutter.\n"
        "2. **OOD Class (Class 10):** Dedicated non-digit output neuron.\n"
        "3. **Confidence & Entropy Gate:** Rejects ambiguous shapes."
    )

uploaded_file = st.file_uploader(
    "Upload an image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image_bytes = uploaded_file.read()
    original_pil = Image.open(uploaded_file)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Uploaded Image")
        st.image(original_pil, use_container_width=True)

    # Step 1: OpenCV Structural & Polarity Validation
    is_valid, status_msg, model_input, processed_28x28 = validate_and_preprocess_image(image_bytes)

    if not is_valid:
        with col2:
            st.subheader("Result")
            st.error(f"🚫 **Image Rejected**\n\n{status_msg}")
    else:
        with col2:
            st.subheader("Preprocessed (28×28)")
            st.image(processed_28x28, width=160, clamp=True)

        # Step 2: CNN Inference
        probs = model.predict(model_input, verbose=0)[0]
        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class])
        entropy = calculate_entropy(probs)

        st.divider()

        # Step 3: OOD Class & Confidence Threshold Check
        if predicted_class == 10:
            st.error(
                f"🚫 **Image Rejected: Non-Digit Detected**\n\n"
                f"The neural network classified this input as a non-digit pattern "
                f"(Non-Digit Confidence: **{confidence * 100:.2f}%**)."
            )
        elif confidence < conf_thresh or entropy > MAX_ENTROPY_THRESHOLD:
            st.error(
                f"🚫 **Image Rejected: Low Confidence / Unrecognized Shape**\n\n"
                f"Closest digit match was **{predicted_class}** at **{confidence * 100:.2f}%** confidence "
                f"(below the required **{conf_thresh * 100:.0f}%** threshold)."
            )
        else:
            st.success(f"✅ **Predicted Digit: {predicted_class}**")
            st.metric(label="Confidence Score", value=f"{confidence * 100:.2f}%")

            # Probability distribution bar chart for digits 0-9
            st.subheader("Digit Probability Distribution (0–9)")
            digit_probs = {str(i): float(probs[i]) for i in range(10)}
            st.bar_chart(digit_probs)