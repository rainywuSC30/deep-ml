import numpy as np

def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Calculate the Silhouette Score for clustering evaluation.
    
    X: shape (n_samples, n_features) - data points
    labels: shape (n_samples,) - cluster label for each point
    
    Returns: silhouette score (float between -1 and 1)
    """
    n = X.shape[0]
    clusters = np.unique(labels)
    if len(clusters) == 1 or len(clusters) == n:
        return 0
    scores = np.zeros(n)
    for i in range(n):
        mask = labels == labels[i]
        if np.sum(mask) == 1:
            continue
        distance = np.sqrt(np.sum((X - X[i])**2, axis=1))
        a = np.sum(distance[labels == labels[i]]) / (np.sum(mask) - 1)
        b = min(np.mean(distance[labels == k]) for k in clusters if k != labels[i])
        denominator = max(a, b)
        if denominator > 0:
            scores[i] = (b - a) / denominator
    return np.mean(scores)