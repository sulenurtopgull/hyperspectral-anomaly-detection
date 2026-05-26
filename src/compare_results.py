import argparse
import json
from pathlib import Path

import pandas as pd


def load_metrics(metrics_dir):
    rows = []
    for path in sorted(metrics_dir.glob("*_rx_metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "dataset": metrics["dataset"],
                "model": metrics["model"],
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["average_precision"],
                "detection_rate": metrics["detection_rate"],
                "false_alarm_rate": metrics["false_alarm_rate"],
                "anomaly_pixels": metrics["anomaly_pixels"],
                "total_pixels": metrics["total_pixels"],
            }
        )
    if not rows:
        raise RuntimeError(f"No metric files found in {metrics_dir}")
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False)


def save_markdown(results, output_path):
    lines = ["# RX Detector Comparison", ""]
    lines.append(results.to_markdown(index=False, floatfmt=".4f"))
    lines.append("")
    best = results.iloc[0]
    lines.append(
        f"Best ROC-AUC: {best['dataset']} with {best['model']} "
        f"(ROC-AUC={best['roc_auc']:.4f})."
    )
    Path(output_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Compare RX anomaly detection results.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()

    metrics_dir = args.project_root / "results" / "metrics"
    results = load_metrics(metrics_dir)
    csv_path = metrics_dir / "experiment_comparison.csv"
    md_path = metrics_dir / "experiment_comparison.md"
    results.to_csv(csv_path, index=False)
    save_markdown(results, md_path)
    print(results.to_string(index=False))
    print(f"Saved: {csv_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
