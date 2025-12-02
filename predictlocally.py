# predictlocally.py
import cv2
import numpy as np
from tensorflow.keras.models import load_model

img_size = (224, 224)
model = load_model('models/skin_cancer_detection_model.h5')  # ensure this path exists

cap = cv2.VideoCapture(0)   # 0 is default camera

if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert BGR -> RGB and resize
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, img_size)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)[0][0]  # sigmoid output (0..1)
    prob = float(pred)

    if prob > 0.5:
        label = f'Cancer ({prob:.2f})'
        color = (0, 0, 255)   # red in BGR for high risk
    else:
        label = f'Non-Cancer ({1-prob:.2f})'
        color = (0, 255, 0)   # green

    # Show label on original BGR frame
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.imshow('Live Prediction', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
