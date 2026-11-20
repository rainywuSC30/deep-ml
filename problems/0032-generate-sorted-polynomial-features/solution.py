import numpy as np
from itertools import combinations_with_replacement

def polynomial_features(X, degree):
    n, k = X.shape
    res = np.ones((n, 1))
    for d in range(1, degree + 1):
        for indices in combinations_with_replacement(np.arange(k), d):
            feature = np.prod(X[:, indices], axis=1)
            res = np.concatenate((res, feature[:, None]), axis=1)
    return np.sort(res, axis=1)