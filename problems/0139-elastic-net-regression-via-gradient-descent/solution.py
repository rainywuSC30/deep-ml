import numpy as np

def elastic_net_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha1: float = 0.1,
    alpha2: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4,
) -> tuple:
    n, d = X.shape
    w = np.zeros(d)
    b = 0
    for _ in range(max_iter):
        e = X @ w + b - y
        gw = 1 / n * X.T@e + alpha1*np.sign(w) + 2*alpha2*w
        if np.sum(np.abs(gw)) < tol:
            break
        gb = np.mean(e)
        w -= learning_rate*gw
        b -= learning_rate*gb
    return w, b