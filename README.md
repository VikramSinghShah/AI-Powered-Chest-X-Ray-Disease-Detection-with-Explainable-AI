# 🩺 AI-Powered Chest X-Ray Disease Detection with Explainable AI

An end-to-end Deep Learning and Explainable AI solution for automated chest X-ray disease classification. The system combines **DenseNet121**, **Grad-CAM**, **Test-Time Augmentation (TTA)** and a **Streamlit** dashboard to assist in detecting common thoracic conditions from chest X-ray images.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Accuracy](https://img.shields.io/badge/Accuracy-92%25-brightgreen)
![AUC](https://img.shields.io/badge/AUC-98.8%25-brightgreen)

---

## ✨ Key Features

- Disease prediction for four chest conditions
- AI explainability using Grad-CAM heatmaps
- Top-3 disease probability analysis
- Confidence-aware uncertainty detection
- Automated PDF diagnostic report generation
- Interactive healthcare dashboard

---

## 📌 Problem Statement

Chest X-ray interpretation requires expertise and can be time-consuming in high-volume clinical environments.

This project builds an AI-assisted diagnostic support system that classifies chest X-rays into:

| Class | Description |
|---|---|
| COVID | COVID-19 related findings |
| Lung Opacity | Non-COVID lung opacity |
| Normal | No abnormality detected |
| Viral Pneumonia | Viral pneumonia findings |

The solution pairs deep learning classification with explainable AI to improve transparency and trust.

---

## 🎯 Project Objectives

- Develop an accurate deep learning model for chest X-ray classification
- Improve robustness through transfer learning and fine-tuning
- Visualize model decisions using Grad-CAM
- Detect uncertain predictions using confidence thresholds
- Generate professional diagnostic PDF reports
- Build an interactive healthcare dashboard for end users

---

## 🏥 System Architecture

```text
          Chest X-Ray Image
                  │
                  ▼
         Image Preprocessing
                  │
                  ▼
          DenseNet121 Model
                  │
                  ▼
   Test-Time Augmentation (TTA)
                  │
                  ▼
        Confidence Evaluation
                  │
                  ▼
        Disease Classification
                  │
                  ▼
    Top-3 Probability Analysis
                  │
      ┌───────────┴───────────┐
      ▼                       ▼
 Grad-CAM Heatmap         PDF Report
      │                       │
      └───────────┬───────────┘
                  ▼
        Streamlit Dashboard
```

---

## 🧠 Model Architecture

**Base model:** DenseNet121, pretrained on ImageNet. Transfer learning is used to leverage its strong feature extraction capabilities.

**Custom classification head:**

```python
GlobalAveragePooling2D()

Dense(1024, activation="relu")
BatchNormalization()
Dropout(0.5)

Dense(768, activation="relu")
BatchNormalization()
Dropout(0.4)

Dense(512, activation="relu")
BatchNormalization()
Dropout(0.3)

Dense(4, activation="softmax")
```

---

## 🔬 Explainable AI (Grad-CAM)

Grad-CAM highlights the regions of the X-ray that most influenced the model's prediction.

- ✅ Improved transparency
- ✅ Model interpretability
- ✅ Clinical validation support
- ✅ Enhanced trust in AI decisions

---

## 📊 Dataset

**Classes:** `COVID`, `Lung_Opacity`, `Normal`, `Viral_Pneumonia`

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| COVID | 2,531 | 542 | 543 |
| Lung_Opacity | 4,208 | 902 | 902 |
| Normal | 7,134 | 1,529 | 1,529 |
| Viral_Pneumonia | 941 | 202 | 202 |

---

## ⚙️ Training Strategy

**Image resolution:** 384 × 384

**Data augmentation:**

```python
rotation_range=12
zoom_range=0.15
brightness_range=(0.85, 1.15)
width_shift_range=0.05
height_shift_range=0.05
horizontal_flip=True
fill_mode="nearest"
```

**Loss function:** `CategoricalFocalCrossentropy()` — improves learning on challenging and minority classes.

**Class weighting:** Additional weight applied to `Lung_Opacity` to reduce confusion with the `Normal` class.

**Fine-tuning strategy:**

| Phase | Description |
|---|---|
| Phase 1 | Feature extraction with DenseNet121 frozen |
| Phase 2 | Last 100 DenseNet layers unfrozen and fine-tuned |

---

## 🚀 Model Optimization Techniques

- ✅ **Transfer Learning** – DenseNet121 pretrained on ImageNet
- ✅ **Fine-Tuning** – last DenseNet layers retrained
- ✅ **Class Weights** – reduce imbalance effects
- ✅ **Focal Loss** – better learning on difficult samples
- ✅ **Test-Time Augmentation (TTA)** – predictions averaged over Original, Horizontal Flip, Brighter and Darker variants, improving stability and overall performance
- ✅ **Confidence-Aware Prediction Logic** – predictions are labelled *High Confidence*, *Medium Confidence* or *Low Confidence / Uncertain* based on prediction confidence and the probability gap between top classes

---

## 📈 Final Model Performance

### Overall Metrics

| Metric | Score |
|---|---:|
| Accuracy | 92.00% |
| Precision | 92.00% |
| Recall | 92.00% |
| F1 Score | 92.00% |
| AUC | 98.80% |

### Class-Wise Performance

| Disease | Precision | Recall | F1 Score |
|---|---:|---:|---:|
| COVID | 96% | 91% | 93% |
| Lung_Opacity | 88% | 90% | 89% |
| Normal | 93% | 94% | 93% |
| Viral_Pneumonia | 94% | 95% | 94% |

---

## 📉 Confusion Matrix Analysis

The largest confusion pair was **Normal ↔ Lung_Opacity**. After optimization, misclassifications dropped significantly:

| Error type | Before | After |
|---|---:|---:|
| Lung_Opacity → Normal | 103 | 82 |
| Normal → Lung_Opacity | 92 | 75 |

---

## 🖥️ Streamlit Dashboard Features

- ✅ Chest X-ray upload
- ✅ Real-time disease prediction
- ✅ Confidence evaluation
- ✅ Top-3 disease probabilities
- ✅ Interactive probability bar chart
- ✅ Grad-CAM heatmap visualization
- ✅ Uncertain prediction detection
- ✅ PDF report download
- ✅ Medical disclaimer section

---

## 📄 Automated PDF Report

Each generated report contains:

- Patient analysis and clinical assessment
- Top-3 predictions, confidence score and risk level
- Original chest X-ray and Grad-CAM visualization
- Clinical recommendation
- Model performance metrics
- Disclaimer and page numbering

---

## 🛠️ Technology Stack

| Category | Tools |
|---|---|
| Programming | Python |
| Deep Learning | TensorFlow, Keras, DenseNet121 |
| Data Handling | NumPy, Pandas |
| Visualization | Plotly, Matplotlib |
| Explainable AI | Grad-CAM |
| Web Application | Streamlit |
| PDF Reporting | ReportLab |
| Database | SQLite |

---

## 📂 Project Structure

```text
Chest-XRay-Disease-Detection/
│
├── app.py                  # Streamlit dashboard
├── train.py                # Model training
├── predict.py              # Inference with TTA & confidence logic
├── gradcam.py              # Grad-CAM generation
├── report_generator.py     # PDF report generation
├── database.py             # SQLite database handling
├── config.py               # Configuration
│
├── models/
│   ├── best_model.keras
│   └── final_model.keras
│
├── reports/                # Generated PDF reports
├── assets/
│
├── dataset_split/
│   ├── train/
│   ├── valid/
│   └── test/
│
├── requirements.txt
└── README.md
```

---

## ▶️ Installation

**1. Clone the repository**

```bash
git clone https://github.com/VikramSinghShah/AI-Powered-Chest-X-Ray-Disease-Detection-with-Explainable-AI.git
cd AI-Powered-Chest-X-Ray-Disease-Detection-with-Explainable-AI
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

---

## 🏋️ Train the Model

```bash
python train.py
```

## 🚀 Launch the Dashboard

```bash
streamlit run app.py
```

---

## ⚠️ Medical Disclaimer

This project is intended for **educational, research and decision-support purposes only**.

The predictions generated by the AI model:

- Must not be considered definitive medical diagnoses
- Should not replace professional medical judgment
- Require review by a qualified healthcare professional
- Should be interpreted alongside clinical findings and radiological assessment

---

## 🌟 Future Improvements

- Lung segmentation pipeline
- Model ensemble (DenseNet + EfficientNet)
- Confidence calibration
- DICOM support
- Multi-hospital validation
- Cloud deployment
- Radiologist feedback integration

---

## 👨‍💻 Author

**Vikram Singh Shah**
Post Graduate Program in Data Science & Analytics with AI

**Skills demonstrated:** Deep Learning · Computer Vision · Transfer Learning · Explainable AI · Streamlit Development · Model Optimization · Healthcare Analytics · Data Visualization · PDF Reporting · End-to-End ML Deployment
