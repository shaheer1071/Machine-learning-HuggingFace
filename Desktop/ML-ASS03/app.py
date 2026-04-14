import streamlit as st
from transformers import pipeline
from PIL import Image

# Set page config for a professional feel
st.set_page_config(page_title="Vision AI", page_icon="👁️", layout="centered")

# Custom CSS for "Elegant" styling
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #007bff; color: white; }
    </style>
    """, unsafe_allow_html=True)

st.title("👁️ Vision Transformer (ViT)")
st.write("A professional tool for high-accuracy image classification.")

# Cache the model so it doesn't reload on every button click
@st.cache_resource
def load_model():
    return pipeline("image-classification", model="google/vit-base-patch16-224")

classifier = load_model()

# UI Layout
uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.image(image, caption='Uploaded Image', use_container_width=True)
    
    with col2:
        st.subheader("Classification Results")
        with st.spinner('Analyzing...'):
            results = classifier(image)
            for res in results:
                # Progress bar reflects the confidence score
                st.write(f"**{res['label'].capitalize()}**")
                st.progress(res['score'])