from pathlib import Path
import streamlit as st
import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from PIL import Image, ImageOps

st.set_page_config(page_title="Mango FPO | Ripeness", page_icon="🥭")
st.caption("MANGO FPO  /  QUALITY CHECK")
st.title("Mango ripeness")
st.write("Upload one mango on a plain background, photographed in even daylight.")
path = Path("models/v2/vision/mobilenet_20261224_220424_388635/best.pt")

@st.cache_resource
def load_model(filename, modified):
    ck = torch.load(filename, map_location="cpu", weights_only=True)
    labels = ck["labels"]
    model = mobilenet_v3_small(weights=None, num_classes=len(labels))
    model.load_state_dict(ck["state_dict"])
    return model.eval(), MobileNet_V3_Small_Weights[ck["weights"]].transforms(), labels

if not path.is_file():
    st.error(f"Run from the project root. Missing {path}")
    st.stop()
photo = st.file_uploader("Select a mango photo", type=["jpg","jpeg","png","webp"])
if photo:
    try:
        with Image.open(photo) as im:
            if im.width*im.height > 25000000:
                st.error("Please resize to 25 megapixels or less.")
                st.stop()
            rgb = ImageOps.exif_transpose(im).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Cannot read this image. Try a smaller JPG or PNG.")
        st.stop()
    model, transform, labels = load_model(str(path),path.stat().st_mtime_ns)
    with torch.inference_mode():
        scores = model(transform(rgb).unsqueeze(0)).softmax(1)[0].tolist()
    ranked = sorted(zip(scores,labels),reverse=True)
    a,b = st.columns(2)
    a.image(rgb,width="stretch")
    with b:
        st.caption("PREDICTED CLASS")
        st.subheader(ranked[0][1])
        for score,label in ranked:
            st.progress(float(score),text=f"{label} · {score:.1%}")
    st.caption("Scores show the model's relative preference. It always picks a class, even for non-mango photos. Verify the fruit manually before grading.")
with st.expander("Model and limitations"):
    st.write("MobileNetV3 Small · 367 held-out photos · 87.47% accuracy · 90.09% macro F1. Semi Ripe had the lowest recall (72.34%). Performance on local farm photos remains unverified.")
