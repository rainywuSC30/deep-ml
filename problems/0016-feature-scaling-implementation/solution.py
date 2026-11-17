import numpy as np

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    mean = np.mean(data, axis=0)
    sigma = np.std(data, axis=0)
    x_min = np.min(data, axis=0)
    x_max = np.max(data, axis=0)
    standardized_data = (data - mean) / sigma
    normalized_data = (data - x_min) / (x_max - x_min)
    return standardized_data, normalized_data