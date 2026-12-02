
# Handwritten Digit Recognition Using Convolutional Neural Networks (CNN)

A Deep Learning-based handwritten digit recognition system built with **Python**, **TensorFlow/Keras**, **OpenCV**, **NumPy**, **Matplotlib**, **Seaborn**, **Scikit-learn**, and **Streamlit**. The system classifies handwritten digits (**0–9**) while rejecting non-digit images such as blank pages, colorful photos/objects, noise, clutter, or multi-character inputs.

## Overview & Non-Digit Rejection Pipeline

A standard 10-class MNIST classifier forces any uploaded image into one of the `0–9` classes. To reliably **reject non-digit photos**, this project uses a **3-tier rejection pipeline**:

1. **OpenCV Structural & Contrast Pre-Filter (`utils/preprocessor.py`):**
   * Rejects blank or low-contrast images (`std < 12.0`).
   * Rejects high-saturation natural photos/scenes (`mean saturation > 65.0`).
   * Applies Otsu thresholding with an adaptive Gaussian fallback for uneven lighting/shadows, normalizes background polarity to dark background / white foreground, and filters out empty or overly cluttered images.
   * Rejects images with too many disconnected regions (`> 3` significant contours) or extreme aspect ratios (`> 2.2` or `< 0.15`), then pads, resizes to `20x20` inside a `28x28` canvas, and shifts by center of mass.
2. **11-Class Out-of-Distribution (OOD) CNN (`train.py`):**
   * Trained on MNIST digits (`0–9`) plus **`Class 10 (Non-Digit)`**, generated from Fashion-MNIST items and synthetic non-digit patterns (noise/textures, rectangles, cross-hatched lines, and solid circles/blobs).
3. **Confidence & Entropy Gate (`app.py`):**
   * Rejects any prediction classified as `Class 10`, below the configurable confidence threshold (`85%` default), or above the Shannon entropy limit (`0.65`).

---

## Model Performance

Evaluated on **11,200 test samples** (10,000 MNIST digits + 1,200 non-digit OOD samples):

* **Overall Test Accuracy:** `99.57%`
* **Macro Average Precision / Recall / F1-Score:** `0.9956` / `0.9956` / `0.9956`
* **Non-Digit (`Class 10`) Precision / Recall / F1-Score:** `1.0000` / `1.0000` / `1.0000`

|          Class          |    Precision    |      Recall      |     F1-Score     |    Support    |
| :----------------------: | :--------------: | :--------------: | :--------------: | :------------: |
|       **0**       |      0.9949      |      0.9980      |      0.9964      |      980      |
|       **1**       |      0.9939      |      0.9974      |      0.9956      |      1135      |
|       **2**       |      0.9961      |      0.9971      |      0.9966      |      1032      |
|       **3**       |      0.9931      |      0.9980      |      0.9956      |      1010      |
|       **4**       |      0.9949      |      0.9959      |      0.9954      |      982      |
|       **5**       |      0.9933      |      0.9944      |      0.9938      |      892      |
|       **6**       |      0.9969      |      0.9948      |      0.9958      |      958      |
|       **7**       |      0.9961      |      0.9922      |      0.9942      |      1028      |
|       **8**       |      0.9979      |      0.9928      |      0.9954      |      974      |
|       **9**       |      0.9950      |      0.9911      |      0.9930      |      1009      |
| **Non-Digit (10)** | **1.0000** | **1.0000** | **1.0000** | **1200** |

![Evaluation Metrics](models/evaluation_metrics.png)

---

## Project Structure

```text
Handwritten-Digit-Recognition-Using-Convolutional-Neural-Networks-CNN/
├── models/
│   ├── classification_report.txt   # Precision, recall, F1-score summary
│   ├── digit_cnn_model.keras       # Trained 11-class CNN model
│   └── evaluation_metrics.png      # Training accuracy curve & confusion matrix
├── utils/
│   └── preprocessor.py             # OpenCV validation & MNIST centering pipeline
├── app.py                          # Streamlit web application
├── train.py                        # Dataset builder, CNN architecture, & evaluation
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore rules
└── README.md                       # Project documentation
```
