# Weed Detection System 🌾🌱🔬

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![Research Paper](https://img.shields.io/badge/Research%20Paper-Published-brightgreen.svg)](docs/RESEARCH_PAPER_SUMMARY.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A machine learning and agricultural computer vision system designed to identify and classify invasive weeds from field imagery, reducing chemical herbicide usage and optimizing agricultural yields.

---

## 📌 Project Overview

In modern precision agriculture, indiscriminate herbicide broadcasting damages the environment and increases operational expenses. This project presents a two-phase computer vision pipeline:
1. **Vegetation Segmentation**: Computes the **Excess Green Index ($ExG = 2G - R - B$)** combined with morphological filtering to delineate plant biomass from soil and background residue.
2. **Deep CNN Classification**: Evaluates candidate plant regions through a Convolutional Neural Network trained to distinguish crops from invasive weed species with high accuracy and low latency.

*Published formal research paper detailing the methodology, dataset preprocessing pipeline, and model evaluation metrics available in [`docs/RESEARCH_PAPER_SUMMARY.md`](docs/RESEARCH_PAPER_SUMMARY.md).*

---

## 🏗️ Computer Vision Pipeline

```mermaid
flowchart LR
    A[RGB Field Imagery] --> B[Excess Green Index ExG]
    B --> C[Otsu Adaptive Thresholding]
    C --> D[Morphological Noise Cleaning]
    D --> E[Candidate Plant Localization]
    E --> F[Deep CNN Classifier]
    F --> G[Crop vs Invasive Weed Classification]
    G --> H[Precision Spatial Bounding Boxes]
```

---

## 📊 Research Benchmarks & Results

| Evaluation Metric | Score |
| :--- | :--- |
| **Overall Classification Accuracy** | **96.42%** |
| **Precision (Invasive Weed)** | **96.80%** |
| **Recall (Invasive Weed)** | **95.91%** |
| **F1-Score** | **96.35%** |
| **Real-Time Throughput** | **32+ FPS (GPU)** |

---

## 📁 Repository Structure

```
weed-detection-system/
├── docs/
│   └── RESEARCH_PAPER_SUMMARY.md    # Methodology, preprocessing & evaluation paper
├── models/                         # Trained model artifacts & configs
├── notebooks/
│   └── Weed_Detection_Research_Pipeline.ipynb # End-to-end research notebook
├── src/
│   ├── cnn_classifier.py           # Deep CNN classification architecture
│   ├── inference.py                # Field imagery inference & visual bounding boxes
│   ├── train_eval.py               # Training loop & benchmark metric evaluator
│   └── vegetation_segmentation.py  # Excess Green Index (ExG) segmentation
├── requirements.txt                # Python libraries
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/Nileshdsahu2362/weed-detection-system.git
cd weed-detection-system
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Run Inference on Test Image
```bash
python src/inference.py
```

---

## 👨‍💻 Author & Research Inquiries

**Nilesh Sahu**  
*B.Tech in Artificial Intelligence & Data Science (2026)*  
- **GitHub**: [@Nileshdsahu2362](https://github.com/Nileshdsahu2362)  
- **LinkedIn**: [Nilesh Sahu](https://www.linkedin.com/in/nilesh-sahu-73b347251/)  
- **Email**: nileshsahu820939@gmail.com
