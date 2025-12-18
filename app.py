import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="Brain Tumor Detection System",
    page_icon="🧠",
    layout="wide"
)

# Hide Streamlit specific warnings and menu
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stApp {
    background-color: #f0f2f6; 
}
</style>
""", unsafe_allow_html=True)

# Title and description
st.title("🧠 Brain Tumor Detection System (AI Powered)")
st.markdown("""
This application uses a Deep Learning model (MobileNetV2) to detect brain tumors from MRI images.
**Upload an MRI image to get started.**
""")

@st.cache_resource
def load_model():
    """Load the trained model."""
    try:
        model = tf.keras.models.load_model('brain_tumor_model.keras')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}. Please ensure 'brain_tumor_model.keras' exists.")
        return None

model = load_model()

def import_and_predict(image_data, model):
    """
    Resize image to 224x224, normalize, and predict.
    """
    size = (224, 224)
    image = ImageOps.fit(image_data, size, Image.Resampling.LANCZOS)
    image = np.asarray(image)
    
    # Normalize (as done in training with rescale=1./255)
    image = image / 255.0
    
    # Expand dims to match batch shape (1, 224, 224, 3)
    img_reshape = np.expand_dims(image, axis=0)
    
    prediction = model.predict(img_reshape)
    
    return prediction

# Sidebar
st.sidebar.header("About")
st.sidebar.info("This system uses Transfer Learning with MobileNetV2 for classification.")

# Main Interface
file = st.file_uploader("Please upload a Brain MRI Image", type=["jpg", "png", "jpeg"])

if file is not None:
    image = Image.open(file)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.image(image, caption='Uploaded MRI Image', use_container_width=True)
    
    with col2:
        st.write("## Analysis")
        if st.button("Detect Tumor"):
            if model is None:
                st.error("Model not loaded.")
            else:
                with st.spinner("Analyzing..."):
                    prediction = import_and_predict(image, model)
                    
                    # Prediction output is a probability from sigmoid (0 to 1)
                    # Assuming 0 is 'no' and 1 is 'yes' or vice versa.
                    # We need to verify the class indices from training.
                    # Usually flow_from_directory sorts alphanumerically: 'no', 'yes' -> 0, 1.
                    # So < 0.5 is 'no' (No Tumor), > 0.5 is 'yes' (Tumor).
                    
                    confidence = prediction[0][0]
                    
                    if confidence > 0.5:
                        class_label = "Tumor Detected"
                        confidence_score = confidence
                        color = "red"
                    else:
                        class_label = "No Tumor"
                        confidence_score = 1 - confidence
                        color = "green"
                    
                    st.markdown(f"<h3 style='color: {color};'>{class_label}</h3>", unsafe_allow_html=True)
                    st.write(f"Confidence Score: **{confidence_score * 100:.2f}%**")
                    st.progress(int(confidence_score * 100))

else:
    st.write("Please upload an image to view predictions.")
