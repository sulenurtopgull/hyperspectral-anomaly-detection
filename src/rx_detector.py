import numpy as np


def rx_scores(image, regularization=1e-6):
    pixels = image.reshape(-1, image.shape[2]).astype(np.float64)
    mean = pixels.mean(axis=0)
    centered = pixels - mean
    covariance = np.cov(centered, rowvar=False)
    covariance += np.eye(covariance.shape[0]) * regularization
    inverse_covariance = np.linalg.pinv(covariance)
    scores = np.einsum("ij,jk,ik->i", centered, inverse_covariance, centered)
    return scores.reshape(image.shape[:2])


def minmax_normalize(scores):
    score_min = scores.min()
    score_max = scores.max()
    if score_max == score_min:
        return np.zeros_like(scores, dtype=np.float32)
    return ((scores - score_min) / (score_max - score_min)).astype(np.float32)
