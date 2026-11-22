import numpy as np
from typing import Tuple

def gini(y):
    n = y.shape[0]
    vals, counts = np.unique(y, return_counts=True)
    return 1 - np.sum((counts / n) ** 2)

def weighted_gini(x, y, threshold):
    n = x.shape[0]
    mask = x <= threshold
    n_left = np.sum(mask)
    n_right = n - n_left
    g = n_left / n * gini(y[mask]) + n_right / n * gini(y[~mask])
    return g

def find_best_split(X: np.ndarray, y: np.ndarray) -> Tuple[int, float]:
    """Return the (feature_index, threshold) that minimises weighted Gini impurity."""
    n, d = X.shape
    best_g = np.inf
    for j in range(d):
        vec = X[:, j]
        vals = np.sort(np.unique(vec))
        for v in vals:
            g_split = weighted_gini(vec, y, v)
            print(g_split.shape)
            if g_split < best_g:
                best_g = g_split
                threshold = v
                feature_index = j
    return feature_index, threshold
            