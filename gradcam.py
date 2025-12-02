# gradcam.py
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import cv2
from pathlib import Path
import sys

MODEL_PATH = Path("models/mobilenet_model.h5")
IMG_SIZE = (224, 224)

if not MODEL_PATH.exists():
    print("Model not found:", MODEL_PATH)
    sys.exit(1)

model = load_model(str(MODEL_PATH), compile=False)

def make_gradcam(img_path):
    img_path = Path(img_path)

    # Load image
    img = image.load_img(str(img_path), target_size=IMG_SIZE)
    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)

    # Find last convolution layer
    last_conv_name = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_name = layer.name
            break

    if last_conv_name is None:
        raise RuntimeError("No Conv2D layer found in model.")

    # Grad-CAM computation
    grad_model = tf.keras.models.Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(last_conv_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(x)
        loss = preds[:, 0]  # first logit

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2)).numpy()

    conv_outputs = conv_outputs.numpy()[0]

    for i in range(pooled_grads.shape[-1]):
        conv_outputs[:, :, i] *= pooled_grads[i]

    heatmap = np.mean(conv_outputs, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    heatmap /= (heatmap.max() + 1e-8)

    # Resize heatmap
    heatmap = cv2.resize(heatmap, IMG_SIZE)
    heatmap = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Load original image for overlay
    orig = cv2.imread(str(img_path))
    orig = cv2.resize(orig, IMG_SIZE)

    # Blend heatmap and original image
    output = cv2.addWeighted(orig, 0.6, heatmap_colored, 0.4, 0)

    # Save output
    out_dir = Path("gradcam_out")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{img_path.stem}_gradcam.jpg"

    cv2.imwrite(str(out_path), output)
    print("Saved Grad-CAM image to:", out_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python gradcam.py <path_to_image>")
        sys.exit(1)

    make_gradcam(sys.argv[1])
