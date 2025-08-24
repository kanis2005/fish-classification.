import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# -----------------------------
# Load your trained model
# -----------------------------
model = load_model("best_model.h5")

# Define image size (same as training)
IMG_SIZE = 224   # change if your training used different size
class_names = [
    "animal fish", "animal fish bass", "fish sea_food black_sea_sprat",
    "fish sea_food gilt_head_bream", "fish sea_food hourse_mackerel",
    "fish sea_food red_mullet", "fish sea_food red_sea_bream",
    "fish sea_food sea_bass", "fish sea_food shrimp",
    "fish sea_food striped_red_mullet", "fish sea_food trout"
]

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🐟 Fish Classification App")
st.write("Upload an image of a fish and the model will predict its category!")

# Upload image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

    # Preprocess the image
    img = image.load_img(uploaded_file, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]

    # Show result
    st.success(f"✅ Predicted Class: **{predicted_class}**")
