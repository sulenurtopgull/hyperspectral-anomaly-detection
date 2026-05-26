# Hyperspectral Anomaly Detection

This project applies a classical hyperspectral anomaly detection baseline to the ABU Airport-Beach-Urban dataset. The goal is to detect rare anomalous pixels from hyperspectral scenes without training a supervised classifier.

The project demonstrates:

- ABU anomaly detection dataset handling
- Ground-truth anomaly map analysis
- RX Detector baseline implementation
- ROC-AUC and average precision evaluation
- Detection rate and false alarm rate reporting
- Full-scene anomaly score and detection map visualization

## Dataset

The ABU Airport-Beach-Urban dataset is a public hyperspectral anomaly detection benchmark distributed by Xudong Kang.

Dataset source: http://xudongkang.weebly.com/data-sets.html

Local scenes used:

| Dataset | File | Image Shape | Anomaly Pixels |
|---|---|---:|---:|
| ABU Airport-1 | `abu-airport-1.mat` | `100 x 100 x 205` | 144 |
| ABU Beach-1 | `abu-beach-1.mat` | `150 x 150 x 188` | 19 |
| ABU Urban-1 | `abu-urban-1.mat` | `100 x 100 x 204` | 67 |

## Method

The baseline model is the Reed-Xiaoli detector, commonly known as RX Detector. It estimates the background mean and covariance from all pixels, then assigns each pixel a Mahalanobis-distance anomaly score.

## Results

| Dataset | Model | ROC-AUC | Average Precision | Detection Rate | False Alarm Rate |
|---|---|---:|---:|---:|---:|
| ABU Airport-1 | RX Detector | 0.8221 | 0.1012 | 0.7083 | 0.2080 |
| ABU Beach-1 | RX Detector | 0.9807 | 0.4405 | 0.9474 | 0.0267 |
| ABU Urban-1 | RX Detector | 0.9907 | 0.4250 | 1.0000 | 0.0685 |

Full comparison outputs:

- `results/metrics/experiment_comparison.csv`
- `results/metrics/experiment_comparison.md`

## Visual Results

### ABU Airport-1

Ground truth:

![Airport Ground Truth](results/figures/airport_ground_truth.png)

RX anomaly score map:

![Airport RX Score Map](results/figures/airport_rx_score_map.png)

RX detection map:

![Airport RX Detection Map](results/figures/airport_rx_detection_map.png)

### ABU Beach-1

Ground truth:

![Beach Ground Truth](results/figures/beach_ground_truth.png)

RX anomaly score map:

![Beach RX Score Map](results/figures/beach_rx_score_map.png)

RX detection map:

![Beach RX Detection Map](results/figures/beach_rx_detection_map.png)

### ABU Urban-1

Ground truth:

![Urban Ground Truth](results/figures/urban_ground_truth.png)

RX anomaly score map:

![Urban RX Score Map](results/figures/urban_rx_score_map.png)

RX detection map:

![Urban RX Detection Map](results/figures/urban_rx_detection_map.png)

## Key Findings

- RX Detector performed strongly on Beach and Urban scenes with ROC-AUC above 0.98.
- Airport was more difficult, with ROC-AUC 0.8221 and a higher false alarm rate.
- Average precision is lower than ROC-AUC because anomalies are very rare, especially in Beach-1 with only 19 anomaly pixels.

## Project Structure

```text
proje2/
  data/             # Local .mat files, not tracked by Git
  notebooks/        # Exploratory notebooks
  src/              # Python source code
  results/
    figures/        # Visual outputs
    metrics/        # JSON/CSV/Markdown metrics
    scores/         # Local .npy score maps, not tracked by Git
```

## Reproduce

Use Python 3. On this machine, `python` points to Python 2.7, so use `py -3`.

```powershell
py -3 src\run_rx.py --dataset all
py -3 src\compare_results.py
```

Large `.mat` files are intentionally excluded from Git.
