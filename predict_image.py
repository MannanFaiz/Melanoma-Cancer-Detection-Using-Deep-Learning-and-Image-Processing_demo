# predict_image.py
import sys
from pathlib import Path
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

MODEL_PATH = Path("models/skin_cancer_detection_model.h5")
IMG_SIZE = (224, 224)   # must match training
THRESHOLD = 0.5         # > threshold => Cancer (melanoma)

if not MODEL_PATH.exists():
    print("Model not found at", MODEL_PATH)
    sys.exit(1)

model = load_model(str(MODEL_PATH), compile=False)
print("Loaded model:", MODEL_PATH)

def preprocess(img_path):
    img = Image.open(img_path).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype(np.float32) / 255.0
    arr = np.expand_dims(arr, 0)
    return arr

def predict(img_path):
    x = preprocess(img_path)
    p = float(model.predict(x)[0][0])
    if p > THRESHOLD:
        label = "Cancer"
        prob = p
    else:
        label = "Non_Cancer"
        prob = 1 - p
    return label, prob, p

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_image.py <path_to_image>")
        sys.exit(1)
    path = Path(sys.argv[1])
    if not path.exists():
        print("Image not found:", path)
        sys.exit(1)
    label, prob, raw = predict(path)
    print(f"Image: {path.name}  => Predicted: {label}  prob={prob:.4f}  raw_sigmoid={raw:.4f}")
