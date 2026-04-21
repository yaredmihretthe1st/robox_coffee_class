import streamlit as st
import joblib
import tempfile
import os
from PIL import Image
import sys

# Add project root to Python path (important for loading custom feature extractor)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(
    page_title="Coffee Bean Classifier",
    page_icon="☕",
    layout="centered"
)

st.title("☕ Coffee Bean Quality Classifier")
st.markdown("Upload a photo of coffee beans to classify as **Premium** or **Defect**")

# Load the trained Pipeline
MODEL_PATH = "models/knn_coffee_classifier.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model not found! Please run `python train_model.py` first.")
    st.stop()

try:
    pipeline = joblib.load(MODEL_PATH)
    st.success("✅ KNN Pipeline loaded successfully!")
except Exception as e:
    st.error(f"❌ Failed to load model: {e}")
    st.stop()

# File uploader
uploaded_file = st.file_uploader("Upload a coffee bean photo", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Coffee Bean Image", use_column_width=True)

    # Save uploaded file temporarily so the feature extractor can read it
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
        tmp.write(uploaded_file.getbuffer())
        temp_path = tmp.name

    try:
        # Make prediction using the full pipeline
        prediction = pipeline.predict([temp_path])[0]          # 'premium' or 'defect'
        probabilities = pipeline.predict_proba([temp_path])[0] # confidence scores

        # Get confidence percentage for the predicted class
        confidence = max(probabilities) * 100

        # Nice result display
        if prediction == "premium":
            st.success(f"✅ **PREMIUM** Quality (Confidence: {confidence:.1f}%)")
        else:
            st.error(f"❌ **DEFECT** Quality (Confidence: {confidence:.1f}%)")

        # Show probability bar
        st.write("**Prediction Confidence**")
        prob_dict = {
            "Premium": probabilities[list(pipeline.classes_).index("premium")],
            "Defect": probabilities[list(pipeline.classes_).index("defect")]
        }
        st.bar_chart(prob_dict)

    finally:
        # Clean up temporary file
        if os.path.exists(temp_path):
            os.unlink(temp_path)

st.caption("Built with KNN Pipeline • Color features + Histogram")