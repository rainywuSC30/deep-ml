import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    """
    Perform PCA and return the top k principal components.
    
    Args:
        data: Input array of shape (n_samples, n_features)
        k: Number of principal components to return
    
    Returns:
        Principal components of shape (n_features, k), rounded to 4 decimals.
        Each eigenvector's sign is fixed so its first non-zero element is positive.
    """
    n = data.shape[0]
    x_mean = np.mean(data, axis=0)
    x_std = np.std(data, axis=0)
    data_norm = (data - x_mean) / x_std 
    co_vars = data_norm.T @ data_norm / (n - 1)
    eigh_vals, eigh_vecs = np.linalg.eigh(co_vars)
    order = np.argsort(eigh_vals)[::-1]
    components = eigh_vecs[:, order[:k]]
    for i in range(k):
        direction = components[:, i]
        if direction[0] < 0:
            components[:, i] *= -1
    return components
    
