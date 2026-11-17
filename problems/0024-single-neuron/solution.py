import numpy as np

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    bias = np.float64(bias)
    n = features.shape[0]
    z = features @ weights + bias
    probabilities = 1 / (1 + np.exp(-z))
    mse = np.sum((probabilities - labels)**2) / n
    return probabilities, mse