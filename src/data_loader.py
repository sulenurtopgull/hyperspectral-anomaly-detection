from pathlib import Path

import numpy as np
from scipy.io import loadmat


DATASETS = {
    "airport": {
        "file": "abu-airport-1.mat",
        "display_name": "ABU Airport-1",
    },
    "beach": {
        "file": "abu-beach-1.mat",
        "display_name": "ABU Beach-1",
    },
    "urban": {
        "file": "abu-urban-1.mat",
        "display_name": "ABU Urban-1",
    },
}


def load_dataset(dataset_name, data_dir):
    if dataset_name not in DATASETS:
        valid_names = ", ".join(DATASETS)
        raise ValueError(f"Unknown dataset '{dataset_name}'. Valid names: {valid_names}")

    config = DATASETS[dataset_name]
    mat = loadmat(Path(data_dir) / config["file"])
    image = mat["data"].astype(np.float32)
    ground_truth = mat["map"].astype(np.uint8)
    return image, ground_truth, config


def flatten_image(image):
    height, width, bands = image.shape
    return image.reshape(height * width, bands)
