import numpy as np

def shuffle_data(X, y, seed=None):
    if seed is not None:
        np.random.seed(seed)
    n = X.shape[0]
    perm = np.random.permutation(n)
    X = X[perm]
    y = y[perm]
    return X, y