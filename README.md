# 🩺 Skin Cancer (Melanoma) Detection Using Deep Learning  
*A Deep Learning–based system for detecting melanoma and non-melanoma skin lesions.*

---

## 📌 Overview  
This project uses **Convolutional Neural Networks (CNNs)** with **TensorFlow/Keras** to classify dermoscopic skin images into melanoma vs non-melanoma categories.  
It includes:  
- Image preprocessing  
- Model training (baseline + fine-tuned)  
- Evaluation pipeline  
- Grad-CAM heatmaps for explainability  
- Clean folder structure without heavy datasets/models

⚠️ **Note:**  
The dataset, trained model weights, and large image outputs are excluded from this repository (they must be downloaded separately).

---

## 📂 Project Structure  
Skin-Cancer-Detection--OpenCV-TensorFlow-Keras/
│
├── app.py # Streamlit/Flask app for prediction
├── evaluate_on_val.py # Model evaluation script
├── fine_tune.py # Fine-tuning script for MobileNet / CNN
├── gradcam_out/ # Small sample Grad-CAM heatmaps
├── eval_outputs/ # Accuracy, confusion matrix, charts (light files)
├── requirements.txt # Python dependencies
└── README.md # Project documentation

markdown
Copy code

Excluded directories (not in repo but required for training):  
- `HAM10000_images/` (raw images — 2.6GB)  
- `data/` (preprocessed dataset — 2.6GB)  
- `models/` (trained weights — ~150MB)  
- `misclassified/` (visualization output — ~500MB)  
- `venv/` (Python environment — 2GB)

---

## 🎯 Objectives  
- Detect melanoma at early stages using AI  
- Build a reliable classification system  
- Apply Grad-CAM for medical explainability  
- Create a lightweight inference-ready app  
- Provide a clean repository that excludes heavy files

---

## 🧠 Technologies Used  
### **Deep Learning Frameworks**
- TensorFlow  
- Keras  
- MobileNet / MobileNetV2 (transfer learning)

### **Computer Vision**
- OpenCV  
- Image preprocessing (resizing, normalization, augmentation)

### **ML Tools**
- NumPy  
- Matplotlib  
- Scikit-learn  

### **Deployment**
- Streamlit / Flask  
- Grad-CAM visualization

---

## 🏗️ Model Workflow  
1. **Dataset Loading** — Images organized into class folders  
2. **Preprocessing** — Resize → Normalize → Augment  
3. **Model Training**  
   - Baseline MobileNet model  
   - Fine-tuned model with deeper layers unfrozen  
4. **Evaluation**  
   - Accuracy  
   - Confusion matrix  
   - Per-class metrics  
5. **Explainability**  
   - Grad-CAM heatmaps  
6. **Prediction App**  
   - User uploads image → model predicts → heatmap overlay

---

## 📊 Results  
(Add your own results here)

Example:  
- Baseline model accuracy: **85%**  
- Fine-tuned model accuracy: **92%**  
- ROC-AUC improved with fine-tuning  

---

## 📥 Download Dataset & Models  
These files are **not included in the repo** due to size.  
Add them manually to the project structure:

/HAM10000_images
/data
/models

yaml
Copy code

(You can add Google Drive / Kaggle link here)

---

## 🚀 Running the Project  

### 1. Install dependencies  
pip install -r requirements.txt

bash
Copy code

### 2. Train the model  
python fine_tune.py

shell
Copy code

### 3. Evaluate performance  
python evaluate_on_val.py

shell
Copy code

### 4. Run the web app  
python app.py

yaml
Copy code

---

## 🧪 Grad-CAM Explainability  
This project uses **Grad-CAM** to show which image regions influenced the model’s prediction.  
Outputs appear in:

gradcam_out/

yaml
Copy code

---

## 🧹 Repository Cleanup  
This repo intentionally **excludes**:  
- dataset images  
- preprocessed data  
- trained model weights  
- virtual environment  
- misclassified visualization outputs  

Such large files (5–8 GB total) must be kept locally or uploaded separately (e.g., Google Drive).

---

## 📌 Future Improvements  
- Convert model to TensorFlow Lite  
- Add lesion segmentation with U-Net  
- Build FastAPI-based REST API  
- Ensemble models for higher accuracy  

---

## 📜 License  
This project is for **educational and research** purposes.

---

## 🙌 Acknowledgements  
Dataset: **HAM10000** (Harvard Medical School)  
Libraries: TensorFlow, Keras, OpenCV, Scikit-learn  

---
