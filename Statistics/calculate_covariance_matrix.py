import numpy as np

def calculate_covariance_matrix(vectors: list[list[float]]) -> list[list[float]]:
    X = np.array(vectors, dtype=float)

    # Calculate mean
    mean = np.mean(X, axis = 1, keepdims=True)

    # calculate centroid
    centered = X - mean

    # calculate covariance
    covariance = (centered @ centered.T) / (X.shape[1]  - 1)

    return covariance
