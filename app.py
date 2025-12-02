# app.py — Enhanced Streamlit demo for Melanoma Detection
import streamlit as st
import numpy as np
import cv2
from pathlib import Path
from tensorflow.keras.models import load_model
from PIL import Image
import io
import json
import tensorflow as tf

# --- CONFIG ---
MODEL_PATH = Path("models/mobilenet_model.h5")   # change if needed
IMG_SIZE = (224, 224)
DEFAULT_THRESHOLD = 0.5

st.set_page_config(page_title="Melanoma Detection Demo", layout="wide",
                   initial_sidebar_state="expanded")

# --- STYLES (small visual tweaks) ---
st.markdown(
    """
    <style>
    .title-font {font-size:34px; font-weight:700; color:#0b3d91;}
    .sub-font {font-size:14px; color:#333333;}
    .card {background: linear-gradient(90deg,#ffffff,#f7fbff); padding:14px;border-radius:12px; box-shadow: 0 4px 12px rgba(0,0,0,0.06);}
    .small {font-size:12px; color:#666;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Model loader (cached) ---
@st.cache_resource
def load_my_model(path):
    if not Path(path).exists():
        raise FileNotFoundError(f"Model not found at {path}")
    return load_model(str(path), compile=False)

model = load_my_model(MODEL_PATH)

# --- Utilities ---
def preprocess_image_from_bytes(image_bytes):
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)   # BGR
    if img is None:
        raise ValueError("Could not decode image")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, IMG_SIZE)
    x = img_resized.astype(np.float32) / 255.0
    x = np.expand_dims(x, axis=0)
    return x, img_rgb

def predict_image_array(x):
    raw = float(model.predict(x)[0][0])   # raw = prob(non_melanoma) for this model
    prob_non_melanoma = raw
    prob_melanoma = 1.0 - raw
    return prob_melanoma, prob_non_melanoma, raw

def make_gradcam_from_array(x, orig_img_rgb):
    # x: preprocessed batch (1, h, w, 3), orig_img_rgb: uint8 RGB image resized to IMG_SIZE
    # find last Conv2D layer
    last_conv_name = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_name = layer.name
            break
    if last_conv_name is None:
        raise RuntimeError("No Conv2D layer found in model.")
    grad_model = tf.keras.models.Model(inputs=[model.inputs],
                                      outputs=[model.get_layer(last_conv_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(x)
        loss = preds[:, 0]  # raw = prob(non_melanoma)
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2)).numpy()
    conv_outputs = conv_outputs.numpy()[0]
    for i in range(pooled_grads.shape[-1]):
        conv_outputs[:,:,i] *= pooled_grads[i]
    heatmap = np.mean(conv_outputs, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    heatmap /= (heatmap.max() + 1e-8)
    heatmap = cv2.resize(heatmap, IMG_SIZE)
    heatmap = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    orig_bgr = cv2.cvtColor(orig_img_rgb, cv2.COLOR_RGB2BGR)
    superimposed = cv2.addWeighted(orig_bgr, 0.6, heatmap_colored, 0.4, 0)
    superimposed_rgb = cv2.cvtColor(superimposed, cv2.COLOR_BGR2RGB)
    return superimposed_rgb

# --- Sidebar ---
with st.sidebar:
    st.header("About this demo")
    st.write("This is an educational demo of a skin lesion classifier (HAM10000 dataset). It is NOT a medical device.")
    st.markdown("**Disclaimer:** This model is for demonstration only — do **not** replace professional medical advice or lab testing.")
    st.divider()
    st.subheader("Settings")
    threshold = st.slider("Decision threshold (non-melanoma)", 0.1, 0.9, float(DEFAULT_THRESHOLD), 0.01,
                          help="Lower threshold = more images predicted as 'Melanoma' (higher sensitivity).")
    gradcam_on = st.checkbox("Compute Grad-CAM overlay", value=False, help="Compute heatmap showing model attention (slower).")
    st.divider()
    st.subheader("Examples (optional)")
    examples_dir = Path("examples")
    if examples_dir.exists():
        ex_images = list(examples_dir.glob("*.jpg")) + list(examples_dir.glob("*.png"))
        for ex in (ex_images[:6]):
            st.image(str(ex), width=100, caption=ex.name)
    else:
        st.info("Add example images in ./examples/ to show gallery.")
    st.divider()
    st.write("Need help? Add notes here or contact your supervisor.")
    st.markdown("**Project:** Melanoma Detection — Demo")
    st.caption("Made with ❤️ — Not for clinical use")

# --- Main UI ---
st.markdown('<div class="title-font">Melanoma Detection — Demo</div>', unsafe_allow_html=True)
st.markdown("<div class='sub-font'>Upload a dermatoscopic image. Model outputs probabilities and an explainability overlay (Grad-CAM).</div>", unsafe_allow_html=True)
st.write("")  # spacing

# two-column layout: left = upload & image, right = results
col1, col2 = st.columns([1, 1.1])

with col1:
    uploaded_file = st.file_uploader("Upload an image (jpg/png)", type=["jpg", "jpeg", "png"])
    st.caption("Tip: use clear dermatoscopic images (no heavy blur).")
    if uploaded_file is not None:
        image_bytes = uploaded_file.read()
        try:
            x, img_rgb = preprocess_image_from_bytes(image_bytes)
        except Exception as e:
            st.error(f"Could not read image: {e}")
            st.stop()
        st.image(img_rgb, caption="Uploaded image (RGB)", use_container_width=True)
    else:
        st.info("Upload an image to get started. You can also use example images in the sidebar.")

with col2:
    # placeholder result card
    if uploaded_file is None:
        st.markdown('<div class="card"><strong>Prediction</strong><div class="small">No image yet — upload one to see results.</div></div>', unsafe_allow_html=True)
    else:
        with st.spinner("Running model..."):
            prob_mel, prob_non, raw = predict_image_array(x)
        pred_label = "Non-Melanoma" if prob_non >= threshold else "Melanoma"
        # big metrics
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f"### Result: **{pred_label}**")
        # Show metrics side-by-side
        mcol1, mcol2, mcol3 = st.columns(3)
        mcol1.metric("Prob (Melanoma)", f"{prob_mel:.3f}")
        mcol2.metric("Prob (Non-melanoma)", f"{prob_non:.3f}")
        mcol3.metric("Raw output", f"{raw:.3f}")
        st.write("")  # spacing
        # confidence bar and color
        if pred_label == "Non-Melanoma":
            st.success(f"Model is confident non-melanoma ({prob_non:.2%}).")
            st.progress(int(prob_non * 100))
        else:
            st.warning(f"Suspicious for melanoma ({prob_mel:.2%}). Consider further clinical evaluation.")
            st.progress(int(prob_mel * 100))
        # suggestion text
        st.markdown("**Quick suggestions:**")
        st.markdown("- If suspicious, consult a dermatologist and consider clinical biopsy tests.")
        st.markdown("- Good lighting, higher-resolution dermatoscopy images improve predictions.")
        st.markdown("- This model is a demo only — not a replacement for clinical tests.")
        # download result
        result = {"image_name": uploaded_file.name, "predicted": pred_label,
                  "prob_melanoma": float(prob_mel), "prob_non_melanoma": float(prob_non)}
        st.download_button("Download result (JSON)", json.dumps(result, indent=2), file_name="prediction.json")
        st.markdown("</div>", unsafe_allow_html=True)

        # Grad-CAM (optional)
        if gradcam_on:
            with st.spinner("Computing Grad-CAM (may take a few seconds)..."):
                try:
                    gradcam_img = make_gradcam_from_array(x, img_rgb)
                    st.image(gradcam_img, caption="Grad-CAM overlay (areas model focused on)", use_container_width=True)
                    # option to download gradcam as jpg
                    _, img_pil = cv2.imencode('.jpg', cv2.cvtColor(gradcam_img, cv2.COLOR_RGB2BGR))
                    st.download_button("Download Grad-CAM image", img_pil.tobytes(), file_name=f"{Path(uploaded_file.name).stem}_gradcam.jpg", mime="image/jpeg")
                except Exception as e:
                    st.error(f"Grad-CAM failed: {e}")

# --- Footer / extra info ---
st.markdown("---")
colA, colB = st.columns([2,1])
with colA:
    st.subheader("About model & project")
    st.write("""
    - Dataset: HAM10000 (dermatoscopic lesion images).
    - Model: MobileNetV2 transfer learning.
    - This demo was built for educational purposes and to be used in a project report.
    """)
with colB:
    st.subheader("Important")
    st.info("**Not a medical diagnosis.** Always consult a doctor or lab for clinical decisions.")
    st.caption("For project help, ask the developer or see README.md")

# small FAQ accordion-like
with st.expander("How accurate is this model?"):
    st.write("On the validation set it achieved high accuracy and F1 (check project logs). Use ROC curve to tune operating threshold.")
with st.expander("What to do if result is 'Melanoma'?"):
    st.write("If model flags an image as suspicious, consult a dermatologist immediately. This model is NOT definitive.")
