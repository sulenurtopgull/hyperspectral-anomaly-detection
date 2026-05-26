import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def anomaly_metrics(ground_truth, scores):
    y_true = ground_truth.reshape(-1).astype(np.uint8)
    y_score = scores.reshape(-1)
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j_scores = tpr - fpr
    best_index = int(np.argmax(j_scores))
    threshold = float(thresholds[best_index])
    predictions = (y_score >= threshold).astype(np.uint8)

    tp = int(((predictions == 1) & (y_true == 1)).sum())
    fp = int(((predictions == 1) & (y_true == 0)).sum())
    tn = int(((predictions == 0) & (y_true == 0)).sum())
    fn = int(((predictions == 0) & (y_true == 1)).sum())

    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "best_threshold": threshold,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "detection_rate": 0.0 if (tp + fn) == 0 else float(tp / (tp + fn)),
        "false_alarm_rate": 0.0 if (fp + tn) == 0 else float(fp / (fp + tn)),
        "anomaly_pixels": int(y_true.sum()),
        "total_pixels": int(y_true.size),
    }


def save_metrics(metrics, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
