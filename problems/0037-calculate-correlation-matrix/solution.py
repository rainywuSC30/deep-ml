import numpy as np

def calculate_correlation_matrix(X, Y=None):
    d = X.shape[1]
    if Y is None:
        Y = X
    x_std = np.std(X, axis=0)
    y_std = np.std(Y, axis=0)
    return np.cov(X, Y, rowvar=False, ddof=0)[:d, d:] / (x_std[:, None] * y_std)