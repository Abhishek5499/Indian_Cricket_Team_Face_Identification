import streamlit as st
import cv2
import joblib
import numpy as np

from skimage.feature import hog
from PIL import Image


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Indian Cricket Player Classification",
    page_icon="🏏",
    layout="centered"
)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("player_classifier.pkl")


model = load_model()


# ==========================================
# TITLE
# ==========================================

st.title("🏏 Indian Cricket Player Image Classification")

st.write(
    "Upload an image of a selected Indian cricket player "
    "and the machine learning model will predict the player."
)

st.info(
    "This project is an image-classification system trained "
    "on images of five selected Indian cricket players."
)


# ==========================================
# IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload a cricket player image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# PREDICTION
# ==========================================

if uploaded_file is not None:

    # Display uploaded image
    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        width=400
    )

    # Predict button
    if st.button("🔍 Predict Player"):

        # Convert PIL image to OpenCV format
        image_array = np.array(image.convert("RGB"))

        # Convert RGB to grayscale
        gray = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2GRAY
        )

        # Resize
        gray = cv2.resize(
            gray,
            (128, 128)
        )

        # Extract HOG features
        features = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        # Reshape features
        features = np.array(features).reshape(1, -1)

        # Prediction
        prediction = model.predict(features)[0]

        # Probability
        probabilities = model.predict_proba(features)[0]

        confidence = np.max(probabilities) * 100

        # Display result
        st.success(
            f"🏏 Predicted Player: {prediction}"
        )

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        st.caption(
            "The confidence score represents the model's "
            "estimated probability for its predicted class."
        )


# ==========================================
# PROJECT INFORMATION
# ==========================================

st.markdown("---")

st.subheader("📌 Project Information")

st.write("""
**Machine Learning Algorithm:** Support Vector Machine (SVM)

**Feature Extraction:** Histogram of Oriented Gradients (HOG)

**Number of Classes:** 5

**Players:** Hardik Pandya, Jasprit Bumrah, Ravindra Jadeja,
Rohit Sharma, Virat Kohli
""")