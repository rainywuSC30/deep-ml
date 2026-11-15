import numpy as np

def mini_batch_kmeans(X: np.ndarray, k: int, batch_size: int, max_iters: int, 
                      seed: int = 42) -> list:
    """
    Perform Mini-Batch K-Means clustering.
    
    Args:
        X: Data points of shape (n_samples, n_features)
        k: Number of clusters
        batch_size: Size of each mini-batch
        max_iters: Number of iterations
        seed: Random seed for reproducibility
    
    Returns:
        List of k centroids, each centroid is a list of coordinates
    """
    if seed is not None:
        np.random.seed(seed)
    n_samples = X.shape[0]
    idx = np.random.choice(n_samples, k, replace=False)
    C = X[idx, :]
    cnt_c = {i: 0 for i in range(k)}
    for _ in range(max_iters):
        batch_idx = np.random.choice(n_samples, batch_size, replace=False)
        batch_X = X[batch_idx, :]
        distance = np.sum((batch_X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        x_to_c = np.argmin(distance, axis=1)
        for i, idx in enumerate(x_to_c):
            cnt_c[idx] += 1
            eta = 1 / cnt_c[idx]
            C[idx] = (1 - eta) * C[idx] + eta * batch_X[i]
    return C.tolist()
