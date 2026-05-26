from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_sample_band(image, output_path, title, band_index=None):
    if band_index is None:
        band_index = image.shape[2] // 2
    plt.figure(figsize=(6, 6))
    plt.imshow(image[:, :, band_index], cmap="gray")
    plt.title(f"{title} - Band {band_index}")
    plt.axis("off")
    _save(output_path)


def save_ground_truth(ground_truth, output_path, title):
    plt.figure(figsize=(6, 6))
    plt.imshow(ground_truth, cmap="gray_r")
    plt.title(f"{title} - Ground Truth Anomaly Map")
    plt.axis("off")
    _save(output_path)


def save_score_map(scores, output_path, title):
    plt.figure(figsize=(6, 6))
    plt.imshow(scores, cmap="inferno")
    plt.title(f"{title} - RX Anomaly Score")
    plt.axis("off")
    plt.colorbar(fraction=0.046, pad=0.04)
    _save(output_path)


def save_detection_map(scores, threshold, output_path, title):
    detection = scores >= threshold
    plt.figure(figsize=(6, 6))
    plt.imshow(detection, cmap="gray_r")
    plt.title(f"{title} - RX Detection Map")
    plt.axis("off")
    _save(output_path)


def _save(output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
