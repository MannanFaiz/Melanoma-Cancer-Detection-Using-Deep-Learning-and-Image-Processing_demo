# predict_folder_recursive.py
from pathlib import Path
import csv
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import sys

MODEL_PATH = Path("models/mobilenet_model.h5")
IMG_SIZE = (224,224)
THRESHOLD = 0.5

if not MODEL_PATH.exists():
    print("Model not found at", MODEL_PATH)
    sys.exit(1)

model = load_model(str(MODEL_PATH), compile=False)

def preprocess(p):
    img = Image.open(p).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img).astype(np.float32) / 255.0
    return np.expand_dims(arr,0)

def batch_predict_recursive(root_folder, out_csv="predictions_recursive.csv"):
    root = Path(root_folder)
    imgs = sorted(list(root.rglob("*.jpg")) + list(root.rglob("*.png")))
    if not imgs:
        print("No images found in", root)
        return
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename","folder","pred_label","prob_non_cancer","raw_sigmoid","path"])
        for p in imgs:
            # folder name (relative to root) — e.g. melanoma or non_melanoma
            rel = p.relative_to(root)
            folder = rel.parts[0] if len(rel.parts) > 1 else ""
            x = preprocess(p)
            raw = float(model.predict(x)[0][0])
            prob_non_cancer = 1 - raw
            pred_label = "non_melanoma" if prob_non_cancer >= THRESHOLD else "melanoma"
            w.writerow([p.name, folder, pred_label, f"{prob_non_cancer:.4f}", f"{raw:.4f}", str(p)])
    print(f"Saved {len(imgs)} predictions to {out_csv}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_folder_recursive.py <folder_root> [out_csv]")
        sys.exit(1)
    root = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "predictions_recursive.csv"
    batch_predict_recursive(root, out)
