import numpy as np

def sigmoid(X, w):
    return 1 / (1 + np.exp(-X @ w))

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    n = X.shape[0]
    X = np.concatenate((np.ones((n, 1)), X), axis=1)
    d = X.shape[1]
    y = y.reshape(n, -1)
    w = np.zeros((d, 1)) # (d, 1)
    losses = []
    for _ in range(iterations):
        y_pred = sigmoid(X, w)
        l = -np.sum(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
        losses.append(np.round(l, 4))
        g = X.T @ (sigmoid(X, w) - y)
        w -= learning_rate * g
    return np.round(w.squeeze(axis=1), 4).tolist(), losses