# predict_folder.py
from pathlib import Path
import csv
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import sys

MODEL_PATH = Path("models/mobilenet_model.h5")
IMG_SIZE = (224,224)
THRESHOLD = 0.5  # change later if needed

if not MODEL_PATH.exists():
    print("Model not found at", MODEL_PATH)
    sys.exit(1)

model = load_model(str(MODEL_PATH), compile=False)

def preprocess(p):
    img = Image.open(p).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img).astype(np.float32) / 255.0
    return np.expand_dims(arr,0)

def batch_predict(folder, out_csv="predictions.csv"):
    folder = Path(folder)
    imgs = sorted(list(folder.glob("*.jpg")) + list(folder.glob("*.png")))
    if not imgs:
        print("No images found in", folder)
        return
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename","pred_label","prob_non_cancer","raw_sigmoid","path"])
        for p in imgs:
            x = preprocess(p)
            raw = float(model.predict(x)[0][0])   # raw = prob(model outputs for "melanoma" class as trained)
            # we assume class mapping during training: melanoma=0, non_melanoma=1
            # raw is sigmoid for 'melanoma' (as used in training), so non-cancer prob = 1-raw
            prob_non_cancer = 1 - raw
            pred_label = "non_melanoma" if prob_non_cancer >= THRESHOLD else "melanoma"
            w.writerow([p.name, pred_label, f"{prob_non_cancer:.4f}", f"{raw:.4f}", str(p)])
    print(f"Saved {len(imgs)} predictions to {out_csv}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_folder.py <folder_with_images> [out_csv]")
        sys.exit(1)
    folder = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "predictions.csv"
    batch_predict(folder, out)
