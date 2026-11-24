import numpy as np

def dbscan(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """
    Implement DBSCAN clustering algorithm.
    
    Parameters:
    - X: 2D numpy array of shape (n_samples, n_features)
    - eps: Maximum distance between two samples to be considered neighbors
    - min_samples: Minimum number of samples in a neighborhood for a core point
    
    Returns:
    - labels: 1D numpy array of cluster labels (-1 for noise points)
    """
    n_samples, n_features = X.shape
    distance = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    res = np.array([-1] * n_samples)
    n_cluster = 0
    def expand(i):
        mask_i = distance[i] < eps
        for j in range(n_samples):
            if mask_i[j] and res[j] == -1:
                res[j] = n_cluster
                mask_j = distance[j] < eps
                if np.sum(mask_j) >= min_samples:
                    expand(j)
        
    for i in range(n_samples):
        if res[i] != -1: continue
        mask = distance[i] < eps
        if np.sum(mask) >= min_samples:
            res[i] = n_cluster
            expand(i)
            n_cluster += 1
    return res
        
    