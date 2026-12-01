import math

import numpy as np


def ols_inference(X: np.ndarray, y: np.ndarray) -> tuple:
    """Least-squares fit with an intercept, plus inference on each coefficient.

    Args:
        X (np.ndarray): (n, p) design matrix without an intercept column.
        y (np.ndarray): (n,) target.

    Returns:
        tuple: (coef, se, t, p), each a length-(p+1) array, intercept first.
    """
    n_samples, n_features = X.shape
    D = np.column_stack(
        (np.ones((n_samples, 1)),
        X)
    )
    w, rss, _, _ = np.linalg.lstsq(D, y, rcond=None)
    sigma2 = rss / (n_samples - n_features - 1)
    var_w = sigma2 * np.linalg.inv(D.T @ D)
    se = np.sqrt(np.diag(var_w))
    t = w / se
    p = [2 * (1 - (1 / 2 * (1 + math.erf(np.abs(t_j) / np.sqrt(2)))))
    for t_j in t]
    return w, se, t, p
