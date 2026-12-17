import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
from torchvision import models, transforms
from PIL import Image, UnidentifiedImageError

CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]
DESCRIPTIONS = {
    "CNV": "Choroidal Neovascularization: abnormal blood vessel growth under the retina.",
    "DME": "Diabetic Macular Edema: fluid buildup in the central retina.",
    "DRUSEN": "Drusen: small deposits under the retina, often an early sign of macular degeneration.",
    "NORMAL": "No signs of the three conditions were detected.",
}

# Same preprocessing we used for validation and test images
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@st.cache_resource  # load the model only once
def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 4))
    model.load_state_dict(torch.load("resnet18_best.pth", map_location="cpu"))
    model.eval()
    return model


st.set_page_config(page_title="Retinal OCT Classifier", page_icon="👁️")
st.title("👁️ Retinal Disease Detection from OCT Images")
st.warning(
    "**Disclaimer:** This is an educational prototype, not a clinical diagnostic "
    "tool. Do not use it for medical decisions. Consult a qualified eye doctor."
)

uploaded = st.file_uploader("Upload an OCT scan (JPG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("This file could not be read as an image. Please upload a valid JPG or PNG.")
        st.stop()

    st.image(image, caption="Uploaded image", use_container_width=True)

    with st.spinner("Analyzing..."):
        model = load_model()
        x = preprocess(image).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]

    best = int(probs.argmax())
    st.subheader(f"Prediction: {CLASS_NAMES[best]}")
    st.metric("Confidence", f"{probs[best].item():.1%}")
    st.write(DESCRIPTIONS[CLASS_NAMES[best]])

    if probs[best] < 0.70:
        st.info("The model is not very confident. This may not be a typical OCT scan, "
                "or the case may be unclear.")

    st.write("**Probability for each class:**")
    chart = pd.DataFrame({"Probability": probs.numpy()}, index=CLASS_NAMES)
    st.bar_chart(chart)