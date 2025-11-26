import streamlit as st
from streamlit_drawable_canvas import st_canvas
import torch
from src.model import CharacterCNN
from src.dataset import get_mapping
from src.predict import predict_image, load_model
from PIL import Image
import numpy as np
import cv2
import os

st.title("Handwritten Character Recognition")

st.sidebar.header("Settings")
dataset_name = st.sidebar.selectbox("Select Dataset", ["MNIST", "EMNIST"])
model_path = os.path.join("checkpoints", f"{dataset_name}_best.pth")

if not os.path.exists(model_path):
    st.error(f"Model checkpoint not found for {dataset_name}. Please train the model first.")
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dataset_name == 'MNIST':
        num_classes = 10
    else:
        num_classes = 47
        
    model = load_model(model_path, num_classes=num_classes, device=device)
    mapping = get_mapping(dataset_name)

    st.write(f"Draw a {dataset_name[:-1] if dataset_name == 'MNIST' else 'character'} below:")

    # Create a canvas component
    canvas_result = st_canvas(
        fill_color="black",  # Fixed fill color with some opacity
        stroke_width=20,
        stroke_color="white",
        background_color="black",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )

    if canvas_result.image_data is not None:
        # Get the image data
        img_data = canvas_result.image_data
        
        # Convert to PIL Image
        # The canvas returns RGBA, we need grayscale
        # Also, the background is black, stroke is white, which matches MNIST/EMNIST (white on black)
        # But wait, MNIST is white on black? Yes.
        
        if st.button('Predict'):
            # Convert numpy array to PIL Image
            img = Image.fromarray(img_data.astype('uint8'), 'RGBA')
            
            # Save temporary image to pass to predict_image (or modify predict_image to accept PIL)
            # Let's modify predict_image logic here locally for simplicity or save temp
            temp_path = "temp_draw.png"
            img.save(temp_path)
            
            pred, conf = predict_image(model, temp_path, device=device)
            
            label = mapping.get(pred, str(pred))
            st.success(f"Prediction: **{label}**")
            st.info(f"Confidence: {conf:.2f}")
            
            # Display processed image for debugging
            # st.image(temp_path, caption="Processed Image")
