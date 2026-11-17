import numpy as np

def ridge_loss(X: np.ndarray, w: np.ndarray, y_true: np.ndarray, alpha: float) -> float:
    n = X.shape[0]
    loss = 1 / n * np.sum((X @ w - y_true)**2) + alpha * np.sum(w.T @ w)
    return loss
