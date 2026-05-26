import argparse
from pathlib import Path

import numpy as np

from data_loader import DATASETS, load_dataset
from metrics import anomaly_metrics, save_metrics
from rx_detector import minmax_normalize, rx_scores
from visualization import save_detection_map, save_ground_truth, save_sample_band, save_score_map


def run_rx(dataset_name, project_root, regularization):
    image, ground_truth, config = load_dataset(dataset_name, project_root / "data")
    raw_scores = rx_scores(image, regularization=regularization)
    scores = minmax_normalize(raw_scores)
    metrics = anomaly_metrics(ground_truth, scores)
    metrics.update(
        {
            "dataset": config["display_name"],
            "model": "RX Detector",
            "image_shape": list(image.shape),
            "regularization": regularization,
        }
    )

    figures_dir = project_root / "results" / "figures"
    metrics_dir = project_root / "results" / "metrics"
    scores_dir = project_root / "results" / "scores"
    prefix = dataset_name.lower()

    save_sample_band(image, figures_dir / f"{prefix}_sample_band.png", config["display_name"])
    save_ground_truth(ground_truth, figures_dir / f"{prefix}_ground_truth.png", config["display_name"])
    save_score_map(scores, figures_dir / f"{prefix}_rx_score_map.png", config["display_name"])
    save_detection_map(
        scores,
        metrics["best_threshold"],
        figures_dir / f"{prefix}_rx_detection_map.png",
        config["display_name"],
    )
    save_metrics(metrics, metrics_dir / f"{prefix}_rx_metrics.json")
    scores_dir.mkdir(parents=True, exist_ok=True)
    np.save(scores_dir / f"{prefix}_rx_scores.npy", scores)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Run RX anomaly detector on ABU hyperspectral scenes.")
    parser.add_argument("--dataset", choices=["all", *DATASETS.keys()], default="all")
    parser.add_argument("--regularization", type=float, default=1e-6)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()

    dataset_names = DATASETS.keys() if args.dataset == "all" else [args.dataset]
    for name in dataset_names:
        metrics = run_rx(name, args.project_root, args.regularization)
        print(
            f"{metrics['dataset']} RX Detector: "
            f"ROC-AUC={metrics['roc_auc']:.4f}, "
            f"AP={metrics['average_precision']:.4f}, "
            f"DR={metrics['detection_rate']:.4f}, "
            f"FAR={metrics['false_alarm_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
