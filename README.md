<div align="center">

# 🔢 NeuralDigit Vision
### **Handwritten Digit Recognition & Non-Digit Rejection Engine (CNN)**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-11--Class%20CNN-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Studio-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Metrics-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

**A deep learning computer vision system that classifies handwritten digits (`0–9`) at `99.57%` test accuracy while actively rejecting non-digit images, noise, colorful scenes, and multi-character clutter.**

[Architecture](#-why-neuraldigit-vision) • [Benchmarks](#-model-performance--benchmarks) • [Structure](#-project-structure) • [Quickstart](#-quickstart)
</div>

---

## ⚡ Why NeuralDigit Vision?

Standard 10-class MNIST classifiers suffer from **closed-world overconfidence**: pass them a selfie, a blank page, random static, or an everyday object, and they still force a `0–9` prediction with high softmax confidence.

**NeuralDigit Vision** solves this with a **3-tier defense-in-depth pipeline** combining OpenCV geometric filtering, an **11-class Out-of-Distribution (OOD) CNN**, and Shannon entropy gating—ensuring only genuine, centered single digits pass through.

```text
                        ┌───────────────────────────────┐
                        │     Input Image / Upload      │
                        └───────────────┬───────────────┘
                                        │
                                        ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│ TIER 1: OpenCV Structural & Contrast Pre-Filter (utils/preprocessor.py)       │
│  • Rejects blank/low-contrast frames (std < 12.0) & colorful scenes (S > 65)  │
│  • Otsu + Adaptive Gaussian thresholding & dark-background polarity alignment │
│  • Contour count (≤ 3) & aspect ratio (0.15 – 2.2) checks → 20×20 in 28×28    │
└───────────────────────────────────────┬───────────────────────────────────────┘
                                        │ Valid Geometry
                                        ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│ TIER 2: 11-Class Out-of-Distribution CNN (train.py)                           │
│  • Trained on MNIST (0–9) + Class 10 (Fashion-MNIST + synthetic OOD shapes)   │
└───────────────────────────────────────┬───────────────────────────────────────┘
                                        │ Class ∈ {0..9}
                                        ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│ TIER 3: Confidence & Shannon Entropy Gate (app.py)                            │
│  • Rejects Class 10 predictions, Confidence < 85%, or Shannon Entropy > 0.65  │
└───────────────────────────────────────┬───────────────────────────────────────┘
                                        │
                         ┌──────────────┴──────────────┐
                         ▼                             ▼
              ✅ Digit Prediction (0–9)     🚫 Non-Digit Rejected
              + Class Confidence Scores     + Diagnostic Reason
```

---

## 🛡️ 3-Tier Non-Digit Rejection Pipeline

| Tier | Module | Gate Rules & Defense Mechanism | What It Blocks |
| :--- | :--- | :--- | :--- |
| **Tier 1** | `utils/preprocessor.py` | • Contrast check (`std ≥ 12.0`)<br>• HSV saturation filter (`mean S ≤ 65.0`)<br>• Otsu + Adaptive Gaussian binarization<br>• Contour limit (`≤ 3`) & aspect ratio (`0.15 – 2.2`)<br>• Center-of-mass `20×20` → `28×28` canvas alignment | Blank pages, washed-out scans, colorful natural photos, multi-digit strings, and fragmented clutter |
| **Tier 2** | `train.py` | • Dedicated **`Class 10 (Non-Digit)`** output neuron<br>• Trained on Fashion-MNIST objects + synthetic noise, rectangles, cross-hatches, and solid blobs | Non-numeric silhouettes, geometric shapes, and structured textures that pass contour checks |
| **Tier 3** | `app.py` | • Rejects `argmax == 10`<br>• Configurable confidence floor (`85%` default)<br>• Shannon entropy ceiling (`≤ 0.65`) | Ambiguous strokes and borderline out-of-distribution inputs |

---

## 📊 Model Performance & Benchmarks

Evaluated on **11,200 test samples** (**10,000** MNIST digits + **1,200** non-digit OOD samples):

<div align="center">

| Overall Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Non-Digit (`Class 10`) F1 |
| :---: | :---: | :---: | :---: | :---: |
| **`99.57%`** | **`0.9956`** | **`0.9956`** | **`0.9956`** | **`1.0000`** |

</div>

### Per-Class Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :---: | :---: | :---: | :---: | :---: |
| **0** | 0.9949 | 0.9980 | 0.9964 | 980 |
| **1** | 0.9939 | 0.9974 | 0.9956 | 1,135 |
| **2** | 0.9961 | 0.9971 | 0.9966 | 1,032 |
| **3** | 0.9931 | 0.9980 | 0.9956 | 1,010 |
| **4** | 0.9949 | 0.9959 | 0.9954 | 982 |
| **5** | 0.9933 | 0.9944 | 0.9938 | 892 |
| **6** | 0.9969 | 0.9948 | 0.9958 | 958 |
| **7** | 0.9961 | 0.9922 | 0.9942 | 1,028 |
| **8** | 0.9979 | 0.9928 | 0.9954 | 974 |
| **9** | 0.9950 | 0.9911 | 0.9930 | 1,009 |
| **Non-Digit (`10`)** | **1.0000** | **1.0000** | **1.0000** | **1,200** |

### Training Curve & Confusion Matrix

<div align="center">
  <img src="models/evaluation_metrics.png" alt="Evaluation Metrics — Training Accuracy Curve & Confusion Matrix" width="85%" />
</div>

---

## 📁 Project Structure

```text
Handwritten-Digit-Recognition-Using-Convolutional-Neural-Networks-CNN/
├── models/
│   ├── classification_report.txt   # Precision, recall, and F1-score evaluation summary
│   ├── digit_cnn_model.keras       # Trained 11-class TensorFlow/Keras CNN weights
│   └── evaluation_metrics.png      # Training accuracy curve & 11×11 confusion matrix
├── utils/
│   └── preprocessor.py             # OpenCV validation, thresholding & MNIST centering pipeline
├── app.py                          # Interactive Streamlit inference & rejection studio
├── train.py                        # OOD dataset builder, CNN architecture & evaluation script
├── requirements.txt                # Project Python dependencies
├── .gitignore                      # Git ignore rules
└── README.md                       # Project documentation
```

---

## 🚀 Quickstart

### 1. Clone the Repository

```bash
git clone [https://github.com/DarshitThumar/Handwritten-Digit-Recognition-Using-Convolutional-Neural-Networks-CNN.git](https://github.com/DarshitThumar/Handwritten-Digit-Recognition-Using-Convolutional-Neural-Networks-CNN.git)
cd Handwritten-Digit-Recognition-Using-Convolutional-Neural-Networks-CNN
```

### 2. Set Up Virtual Environment & Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Train & Evaluate the 11-Class CNN *(Optional — pre-trained model included)*

```bash
python train.py
```

### 4. Launch the Streamlit Application

```bash
streamlit run app.py
```

---

## 🛠️ Tech Stack

* **Deep Learning:** TensorFlow / Keras (11-Class Convolutional Neural Network)
* **Computer Vision:** OpenCV (`cv2`), NumPy
* **Evaluation & Visualization:** Scikit-learn, Matplotlib, Seaborn
* **Frontend & Inference UI:** Streamlit

---
