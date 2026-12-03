
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

st.set_page_config(
    page_title="Aerial Object Classification",
    page_icon="🛩️",
    layout="wide"
)

BASE_DIR = "/content/Aerial_Object_Classification/Models"

CNN_PATH = os.path.join(BASE_DIR, "custom_cnn_final.keras")
MOBILENET_PATH = os.path.join(BASE_DIR, "mobilenetv2_final.keras")

@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model(CNN_PATH)
    mobilenet = tf.keras.models.load_model(MOBILENET_PATH)
    return cnn, mobilenet

st.title("🛩️ Aerial Object Classification")
st.write("Upload an aerial image to classify it as Bird or Drone.")

if not os.path.exists(CNN_PATH) or not os.path.exists(MOBILENET_PATH):
    st.error("Model files not found. Please check the Models folder.")
    st.stop()

try:
    cnn_model, mobilenet_model = load_models()
    st.success("Both models loaded successfully!")

    uploaded_file = st.file_uploader(
        "Upload a Bird or Drone image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        image = image.resize((224, 224))

        st.image(image, caption="Uploaded Image", width=350)

        image_array = np.array(image, dtype=np.float32)

        cnn_input = np.expand_dims(image_array / 255.0, axis=0)
        mobilenet_input = np.expand_dims(
            (image_array / 127.5) - 1.0,
            axis=0
        )

        if st.button("Classify Image"):
            with st.spinner("Analyzing image..."):

                cnn_probability = float(
                    cnn_model.predict(cnn_input, verbose=0)[0][0]
                )

                mobilenet_probability = float(
                    mobilenet_model.predict(
                        mobilenet_input, verbose=0
                    )[0][0]
                )

                cnn_label = "Drone" if cnn_probability >= 0.5 else "Bird"
                mobile_label = (
                    "Drone" if mobilenet_probability >= 0.5 else "Bird"
                )

                cnn_confidence = (
                    cnn_probability if cnn_label == "Drone"
                    else 1 - cnn_probability
                ) * 100

                mobile_confidence = (
                    mobilenet_probability if mobile_label == "Drone"
                    else 1 - mobilenet_probability
                ) * 100

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Custom CNN Result")
                st.success(cnn_label)
                st.write(f"Confidence: {cnn_confidence:.2f}%")

            with col2:
                st.subheader("MobileNetV2 Result")
                st.success(mobile_label)
                st.write(f"Confidence: {mobile_confidence:.2f}%")

            st.info(
                "Confidence is the model's prediction score, "
                "not a guarantee that the prediction is correct."
            )

except Exception as error:
    st.error(f"Error: {error}")
