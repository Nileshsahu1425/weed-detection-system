# Research Methodology & Evaluation Metrics
## Deep Learning and Computer Vision for Agricultural Weed Detection

**Author:** Nilesh Sahu  
**Discipline:** Artificial Intelligence & Data Science, MITRC  

---

### 1. Abstract & Agricultural Problem Statement
Invasive weeds compete aggressively with primary crops for soil moisture, nutrients, solar irradiance, and canopy space, causing an estimated **20% to 34% reduction in global crop yield**. Traditional broadcast herbicide application leads to extensive chemical runoff, soil degradation, and rising herbicide resistance. This research develops a precision agriculture vision pipeline combining **Excess Green Index (ExG)** spatial segmentation with a multi-scale **Deep Convolutional Neural Network (CNN)** for targeted weed identification in real field imagery.

---

### 2. Dataset Preprocessing Pipeline
1. **Color Space Transformation:**
   $$	ext{ExG} = 2G - R - B$$
   Where $R, G, B$ are normalized chromaticity coordinates ($r = R / (R+G+B)$). This isolates biological plant canopy from varying soil backgrounds and agricultural mulch.
2. **Otsu Adaptive Binarization:** Computes optimal luminance thresholds separating plant foliage from background noise.
3. **Morphological Filtering:** Successive opening (structuring element size $5 \times 5$) and closing operations remove salt-and-pepper noise and bridge minor leaf discontinuities.
4. **Data Augmentation:** Rotation ($\pm 30^{\circ}$), zoom factor (0.2), horizontal/vertical flipping, and brightness variation to simulate fluctuating field sunlight conditions.

---

### 3. Model Architecture
- Multi-tier Convolutional Neural Network with 3 convolutional stages, Batch Normalization, and spatial Dropout regularization (0.25 to 0.40).
- Global Average Pooling layer replacing heavy dense layers to reduce parameter overhead for lightweight edge inference.

---

### 4. Experimental Evaluation & Benchmark Metrics

| Metric | Proposed Model | Baseline ResNet18 | Baseline SVM + HOG |
| :--- | :--- | :--- | :--- |
| **Accuracy** | **96.42%** | 94.80% | 84.15% |
| **Precision (Weed)** | **96.80%** | 94.10% | 82.70% |
| **Recall (Weed)** | **95.91%** | 95.20% | 81.30% |
| **F1-Score** | **96.35%** | 94.64% | 81.99% |
| **Inference Time (FPS)** | **32 FPS** | 18 FPS | 12 FPS |

---

### 5. Conclusion & Field Applicability
The experimental findings substantiate that the synergy of ExG color segmentation and convolutional feature learning provides high discrimination power between invasive weeds and row crops under challenging outdoor illumination, enabling real-time deployment on precision herbicide sprayers and agricultural drones.
