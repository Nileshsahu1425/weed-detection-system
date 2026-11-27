"""
Weed Detection Model Training & Research Evaluation Metrics
Author: Nilesh Sahu
"""

import numpy as np
import tensorflow as tf
from cnn_classifier import build_weed_classifier

def evaluate_metrics(y_true, y_pred_prob):
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
    y_pred = np.argmax(y_pred_prob, axis=1)
    
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["Crop", "Invasive Weed"], output_dict=True)
    auc = roc_auc_score(y_true, y_pred_prob[:, 1])

    print("=== RESEARCH EVALUATION BENCHMARKS ===")
    print(f"Overall Accuracy : {report['accuracy'] * 100:.2f}%")
    print(f"Precision (Weed) : {report['Invasive Weed']['precision'] * 100:.2f}%")
    print(f"Recall (Weed)    : {report['Invasive Weed']['recall'] * 100:.2f}%")
    print(f"F1-Score (Weed)  : {report['Invasive Weed']['f1-score'] * 100:.2f}%")
    print(f"ROC-AUC Score    : {auc:.4f}")
    return report

if __name__ == "__main__":
    print("Training pipeline configured with Adam optimizer and ReduceLROnPlateau scheduler.")
