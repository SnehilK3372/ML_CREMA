# Multimodal Emotion Recognition using CREMA-D

## Overview

This project explores emotion recognition using multimodal data from the CREMA-D (Crowd-sourced Emotional Multimodal Actors Dataset). The objective is to classify human emotions by combining information extracted from speech signals and facial expressions.

The project implements an end-to-end machine learning pipeline consisting of audio preprocessing, feature extraction, dimensionality reduction, multimodal feature fusion, and emotion classification.

---

## Dataset

### CREMA-D
https://www.kaggle.com/datasets/orvile/crema-d-emotional-multimodal-dataset

CREMA-D is a multimodal emotion recognition dataset containing recordings of actors expressing various emotions through speech and facial expressions.

### Emotion Categories

* Angry
* Disgust
* Fear
* Happy
* Neutral
* Sad

### Dataset Characteristics

* Approximately 7,000 multimodal samples
* Audio recordings in WAV format
* Corresponding facial images/video frames
* Multiple speakers across diverse demographic groups

---

## Methodology

### Audio Feature Extraction

Several representations were extracted from raw speech signals to capture emotional characteristics.

#### Time-Domain Features

* Zero Crossing Rate (ZCR)
* Signal energy statistics

#### Frequency-Domain Features

* Spectrograms
* Mel-Spectrograms
* Constant-Q Transform (CQT)

#### Statistical Features

* Mean
* Variance
* Standard deviation
* Higher-order statistical descriptors

---

### Visual Feature Processing

Facial images were processed to generate feature vectors suitable for classification.

Processing steps included:

* Image preprocessing
* Feature extraction
* Normalization
* Integration with audio-derived features

---

## Dimensionality Reduction

Principal Component Analysis (PCA) was applied to reduce feature dimensionality while preserving the majority of the information contained in the original feature space.

### Results

* Variance retained after PCA: **95.89%**
* Reduced computational complexity
* Improved feature compactness

---

## Machine Learning Pipeline

```text
Raw Audio + Facial Images
            │
            ▼
 Feature Extraction
(Audio + Visual Features)
            │
            ▼
    Feature Fusion
            │
            ▼
           PCA
            │
            ▼
 Emotion Classification
            │
            ▼
      Model Evaluation
```

---

## Technologies Used

* Python
* NumPy
* Pandas
* SciPy
* Librosa
* Matplotlib
* Scikit-learn

---

## Evaluation

The model was evaluated using standard classification metrics:

* Accuracy
* Macro F1 Score
* Confusion Matrix Analysis

### Results

| Metric                | Value  |
| --------------------- | ------ |
| Accuracy              | 89.1%  |
| Macro F1 Score        | 0.88   |
| PCA Variance Retained | 95.89% |

*Results may vary depending on train-test split and preprocessing configuration.*

---

## Repository Structure

```text
├── data/
│   ├── audio/
│   └── images/
│
├── notebooks/
│   └── emotion_recognition.ipynb
│
├── src/
│   ├── audio_features.py
│   ├── image_features.py
│   ├── pca.py
│   └── classifier.py
│
├── results/
│   ├── plots/
│   └── evaluation/
│
└── README.md
```

---

## Key Contributions

* Implemented a multimodal emotion recognition pipeline.
* Extracted and analyzed multiple audio representations including spectrograms, Mel-spectrograms, and CQT features.
* Combined audio and visual features for emotion classification.
* Applied PCA for dimensionality reduction while retaining 95.89% of the original variance.
* Evaluated classification performance using standard machine learning metrics.

---

## Future Work

Potential improvements include:

* Deep CNN-based visual feature extraction
* Transformer-based audio encoders
* End-to-end multimodal architectures
* Real-time emotion recognition systems
* Deployment as an interactive web application

---

## Author

**Snehil Kumar**

Machine Learning | Signal Processing | Computer Vision | Multimodal AI

GitHub: https://github.com/SnehilK3372
