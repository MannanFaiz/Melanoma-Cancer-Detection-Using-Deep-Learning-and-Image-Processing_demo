# roc_auc_val.py
from pathlib import Path
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

MODEL_PATH = Path("models/mobilenet_model.h5")
IMG_SIZE = (224,224)

if not MODEL_PATH.exists():
    print("Model missing:", MODEL_PATH)
    raise SystemExit(1)

model = load_model(str(MODEL_PATH), compile=False)

y_true = []
y_scores = []

for label_folder, true_label in [("melanoma", 0), ("non_melanoma", 1)]:  # corrected mapping
    folder = Path("data/val") / label_folder
    if not folder.exists():
        print("Missing folder:", folder)
        continue
    for p in sorted(folder.glob("*.jpg")):
        img = Image.open(p).convert("RGB").resize(IMG_SIZE)
        x = np.array(img).astype(np.float32)/255.0
        raw = float(model.predict(np.expand_dims(x,0))[0][0])  # raw = prob(melanoma)
        y_true.append(true_label)
        y_scores.append(raw)   # raw is melanoma prob (we'll use it for ROC)

if not y_true:
    print("No validation images found.")
    raise SystemExit(1)

auc = roc_auc_score(y_true, y_scores)
print("AUC:", auc)

fpr, tpr, thresholds = roc_curve(y_true, y_scores)
plt.figure()
plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
out = Path("roc_val.png")
plt.savefig(str(out))
print("Saved ROC plot to", out)
