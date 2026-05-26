# RX Detector Comparison

| dataset       | model       |   roc_auc |   average_precision |   detection_rate |   false_alarm_rate |   anomaly_pixels |   total_pixels |
|:--------------|:------------|----------:|--------------------:|-----------------:|-------------------:|-----------------:|---------------:|
| ABU Urban-1   | RX Detector |    0.9907 |              0.4250 |           1.0000 |             0.0685 |               67 |          10000 |
| ABU Beach-1   | RX Detector |    0.9807 |              0.4405 |           0.9474 |             0.0267 |               19 |          22500 |
| ABU Airport-1 | RX Detector |    0.8221 |              0.1012 |           0.7083 |             0.2080 |              144 |          10000 |

Best ROC-AUC: ABU Urban-1 with RX Detector (ROC-AUC=0.9907).
