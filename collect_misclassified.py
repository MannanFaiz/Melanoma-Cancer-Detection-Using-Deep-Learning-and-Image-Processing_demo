# collect_misclassified.py
from pathlib import Path
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import shutil
from sklearn.metrics import confusion_matrix
import os

MODEL_PATH = Path("models/mobilenet_model.h5")
IMG_SIZE = (224,224)
THRESH = 0.5

if not MODEL_PATH.exists():
    print("Model not found at", MODEL_PATH)
    raise SystemExit(1)

model = load_model(str(MODEL_PATH), compile=False)
val_root = Path("data/val")
out_dir = Path("misclassified")
out_dir.mkdir(exist_ok=True)

records = []
for label_folder, true_label in [("melanoma", 0), ("non_melanoma", 1)]:   # corrected mapping
    folder = val_root / label_folder
    if not folder.exists():
        print("Missing folder:", folder)
        continue
    for p in sorted(folder.glob("*.jpg")):
        img = Image.open(p).convert("RGB").resize(IMG_SIZE)
        x = np.array(img).astype(np.float32)/255.0
        raw = float(model.predict(np.expand_dims(x,0))[0][0])
        prob_non = 1 - raw
        pred = 1 if prob_non >= THRESH else 0  # 1==non_melanoma
        if pred != true_label:
            sub = out_dir / ("pred_non_melanoma" if pred==1 else "pred_melanoma")
            sub.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, sub / p.name)
        records.append((str(p), true_label, pred, raw))
# summary
y_true = [r[1] for r in records]
y_pred = [r[2] for r in records]
cm = confusion_matrix(y_true, y_pred)
print("Confusion matrix:\n", cm)
print("Misclassified images copied to", out_dir)
