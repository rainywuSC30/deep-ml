import numpy as np

def calinski_harabasz_score(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute the Calinski-Harabasz Index for clustering evaluation.
    
    Args:
        X: numpy array of shape (n_samples, n_features) containing data points
        labels: numpy array of shape (n_samples,) containing cluster assignments
    
    Returns:
        float: Calinski-Harabasz score (higher is better)
    """
    n_samples, n_features = X.shape
    n_clusters = np.max(labels) + 1
    if n_clusters == 1 or n_clusters == n_samples:
        return 0.0
    global_center = np.mean(X, axis=0)
    B, W = 0.0, 0.0
    for i in range(n_clusters):
        points = X[labels == i]
        cores = np.mean(points, axis=0)
        W += np.sum((points - cores)**2)
        B += points.shape[0] * np.sum((cores - global_center)**2)
    CH = B * (n_samples - n_clusters) / (W * (n_clusters - 1))
    return CH
           