import streamlit as st
import keras
import numpy as np
from PIL import Image
import json
from pathlib import Path

# Load metadata & model
APP_DIR = Path(__file__).resolve().parent

with (APP_DIR / "class_names.json").open("r", encoding="utf-8") as f:
    class_names = json.load(f)

MODEL_TYPE = "efficientnet"
IMG_SIZE = (224, 224)

@st.cache_resource
def load_model():
    try:
        return keras.models.load_model(APP_DIR / "best_model.keras", compile=False)
    except FileNotFoundError:
        st.error("Model file 'best_model.keras' not found. Run the notebook first to save the model.")
        return None
    except (ImportError, TypeError, ValueError) as exc:
        st.error(
            "This model was saved with Keras 3.8. Install the project's pinned "
            "dependencies with `python -m pip install -r requirements.txt`, then restart Streamlit."
        )
        st.exception(exc)
        return None

model = load_model()

def preprocess_image_pil(img_pil, model_type=MODEL_TYPE, img_size=IMG_SIZE):
    img = img_pil.convert("RGB").resize(img_size)
    arr = np.array(img).astype(np.float32)
    if model_type == "scratch":
        arr = arr / 255.0
    elif model_type == "mobilenet":
        from keras.applications.mobilenet_v2 import preprocess_input
        arr = preprocess_input(arr)
    elif model_type in ("effnet", "efficientnet"):
        from keras.applications.efficientnet import preprocess_input
        arr = preprocess_input(arr)
    return np.expand_dims(arr, 0)

st.title("Vegetable Classifier 🥕🍅")
uploaded_file = st.file_uploader("Upload a vegetable image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    if model is None:
        st.stop()
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded image", width="stretch")

    x = preprocess_image_pil(image)
    preds = model.predict(x)[0]  # vector of probabilities
    top_idx = np.argmax(preds)
    top_prob = preds[top_idx]

    st.markdown(f"**Prediction:** {class_names[top_idx]}")
    st.markdown(f"**Confidence:** {top_prob:.3f}")

    # Show top-3
    top3 = preds.argsort()[-3:][::-1]
    st.write("Top 3 predictions:")
    for idx in top3:
        st.write(f"{class_names[idx]} — {preds[idx]:.3f}")
