# fine_tune.py
"""
Fine-tune the top layers of a pre-trained MobileNetV2 model saved in models/mobilenet_model.h5.
Adjust N_LAYERS_TO_UNFREEZE and EPOCHS as needed.

Usage:
    python fine_tune.py
"""

import os
from pathlib import Path
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight

# -------- CONFIG --------
MODEL_IN = Path("models/mobilenet_model.h5")       # pretrained model from earlier
MODEL_OUT = Path("models/mobilenet_finetuned.h5")  # where new model is saved
TRAIN_DIR = "data/train"
VAL_DIR = "data/val"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16     # reduce if OOM
EPOCHS = 6          # small number first (you can increase later)
N_LAYERS_TO_UNFREEZE = 50  # last N layers to unfreeze
LR = 5e-6           # very small lr for fine-tuning
USE_CLASS_WEIGHT = True    # compute class weights from train generator
# ------------------------

if not MODEL_IN.exists():
    raise FileNotFoundError(f"Input model not found: {MODEL_IN}")

print("Loading model:", MODEL_IN)
model = load_model(str(MODEL_IN), compile=False)

# Recreate data generators (must match training preprocessing)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    horizontal_flip=True,
    vertical_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.15,
    shear_range=0.1,
    fill_mode='nearest'
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary', shuffle=True
)
val_gen = val_datagen.flow_from_directory(
    VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary', shuffle=False
)

# Compute class weights if requested
class_weight = None
if USE_CLASS_WEIGHT:
    y_train = train_gen.classes  # 0/1 labels according to flow_from_directory mapping
    classes = np.unique(y_train)
    cw = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, cw)}
    print("Computed class weights:", class_weight)

# Unfreeze last N layers
print("Unfreezing last", N_LAYERS_TO_UNFREEZE, "layers")
for layer in model.layers[:-N_LAYERS_TO_UNFREEZE]:
    layer.trainable = False
for layer in model.layers[-N_LAYERS_TO_UNFREEZE:]:
    layer.trainable = True

# Compile with small LR
model.compile(optimizer=Adam(LR), loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

os.makedirs(MODEL_OUT.parent, exist_ok=True)
checkpoint = ModelCheckpoint(str(MODEL_OUT), monitor='val_accuracy', save_best_only=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, verbose=1)

print("Starting fine-tuning for", EPOCHS, "epochs")
model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=[checkpoint, reduce_lr],
    class_weight=class_weight if class_weight else None
)

print("Fine-tuning complete. Saved to:", MODEL_OUT)
