import numpy as np

def layer_normalization(X: np.ndarray, gamma: np.ndarray, beta: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    """
    Perform Layer Normalization.
    """
    np.random.seed(42)
    b, l, d_model = X.shape
    X_mean = np.mean(X, axis=-1, keepdims=True)
    X_std = np.sqrt(np.var(X, axis=-1, keepdims=True) + epsilon)
    X_hat = (X - X_mean) / X_std
    return gamma * X_hat + beta