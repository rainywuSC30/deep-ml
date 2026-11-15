import numpy as np

def kmeans_plus_plus_init(X: np.ndarray, k: int, seed: int = None) -> np.ndarray:
    """
    Initialize k centroids using the K-Means++ algorithm.
    
    Args:
        X: Data points of shape (n_samples, n_features)
        k: Number of centroids to initialize
        seed: Random seed for reproducibility
    
    Returns:
        Centroids of shape (k, n_features)
    """
    if seed is not None:
        np.random.seed(seed)
    n = X.shape[0]
    C = X[np.random.choice(n)][None, :].copy()
    for i in range(k - 1):
        distance = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        d2 = np.min(distance, axis=1)
        p = d2 / np.sum(d2)
        nc = X[np.random.choice(n, p=p)][None,:]
        C = np.concatenate([C, nc])
    return C