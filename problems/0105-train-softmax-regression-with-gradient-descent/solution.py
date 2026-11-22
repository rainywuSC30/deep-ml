import numpy as np

def softmax(X, w):
    Z = np.exp(X @ w)
    return Z / np.sum(Z, axis=1, keepdims=True) # (n, c)

def train_softmaxreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for Softmax regression, optimizing parameters with Cross Entropy loss.
    """
    n_samples = X.shape[0]
    X = np.concatenate((np.ones((n_samples, 1)), X), axis=1)
    n_features = X.shape[1]
    C = np.max(y) + 1
    y = np.eye(C)[y]
    w = np.zeros((n_features, C)) # (d, c)
    losses = []
    for _ in range(iterations):
        sf = softmax(X, w)
        l = -np.sum(y*np.log(sf))
        g = X.T@(sf - y) # (d, c)
        w -= learning_rate * g
        losses.append(l)
    return w.T.tolist(), losses
        
    