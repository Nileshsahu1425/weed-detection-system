"""
Agricultural Vegetation Segmentation & Excess Green Index (ExG)
Author: Nilesh Sahu
"""

import cv2
import numpy as np

def compute_excess_green(image_rgb):
    """
    Calculates Excess Green Index (ExG = 2G - R - B) to isolate green vegetation from soil and residue.
    """
    img_float = image_rgb.astype(np.float32) / 255.0
    r = img_float[:, :, 0]
    g = img_float[:, :, 1]
    b = img_float[:, :, 2]

    # Normalized color coordinates
    denom = r + g + b + 1e-6
    rn = r / denom
    gn = g / denom
    bn = b / denom

    exg = 2.0 * gn - rn - bn
    return exg

def segment_vegetation(image_bgr, min_contour_area=300):
    """
    Segments field imagery into plant regions using ExG and morphological cleaning.
    Returns binary mask and bounding boxes for candidate plant clusters.
    """
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    exg = compute_excess_green(rgb)

    # Otsu automatic thresholding on ExG map
    exg_scaled = np.clip((exg + 1.0) * 127.5, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(exg_scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological opening to remove soil noise and closing to bridge foliage gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Find contours for individual crop/weed candidates
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    plant_boxes = []
    for c in contours:
        if cv2.contourArea(c) >= min_contour_area:
            x, y, w, h = cv2.boundingRect(c)
            plant_boxes.append((x, y, w, h))

    return cleaned_mask, plant_boxes
