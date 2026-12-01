import numpy as np


def interval_halfwidths(X: np.ndarray, y: np.ndarray, x0: np.ndarray, z: float) -> tuple:
    """Half-widths of the mean-response and new-observation intervals at x0.

    Args:
        X (np.ndarray): (n, p) design matrix without an intercept column.
        y (np.ndarray): (n,) target.
        x0 (np.ndarray): (p,) point at which to form the intervals.
        z (float): multiplier, e.g. 1.96 for approximately 95%.

    Returns:
        tuple: (ci_half, pi_half) as floats.
    """
    n_samples, n_features = X.shape 
    D = np.column_stack(
        (np.ones((n_samples, 1)),
         X)
    )
    w, [rss], _, _ = np.linalg.lstsq(D, y, rcond=None)
    sigma2 = rss / (n_samples - n_features - 1)
    d0 = np.asarray(np.concatenate([[1], x0]), dtype=np.float64)
    var_y0 = sigma2 * d0.T @ np.linalg.inv((D.T @ D)) @ d0 
    ci_half = z * np.sqrt(var_y0)
    pi_half = z * np.sqrt(var_y0 + sigma2)
    return float(ci_half), float(pi_half)
