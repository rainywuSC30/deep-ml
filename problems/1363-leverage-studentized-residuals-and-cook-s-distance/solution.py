import numpy as np


def influence_measures(X: np.ndarray, y: np.ndarray) -> tuple:
    """Leverage, studentized residuals and Cook's distance for every observation.

    Args:
        X (np.ndarray): (n, p) design matrix without an intercept column.
        y (np.ndarray): (n,) target.

    Returns:
        tuple: (leverage, studentized, cooks), each a length-n array.
    """
    n_samples, n_features = X.shape
    D = np.column_stack(
        (np.ones((n_samples, 1)),
         X)
    )
    h = np.diag(D @ np.linalg.inv((D.T @ D)) @ D.T) 
    w, [rss], _, _ = np.linalg.lstsq(D, y, rcond=None)
    y_pred = D @ w
    e = y - y_pred
    sigma2 = rss / (n_samples - n_features - 1)
    r = e / np.sqrt(sigma2 * (1 - h))
    d = r ** 2 / (n_features + 1) * h / (1 - h)
    return h, r, d
