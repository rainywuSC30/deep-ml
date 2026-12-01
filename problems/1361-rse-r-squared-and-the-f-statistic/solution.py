import numpy as np


def model_fit_stats(X: np.ndarray, y: np.ndarray) -> tuple:
    """Residual standard error, R-squared and the overall F-statistic.

    Args:
        X (np.ndarray): (n, p) design matrix without an intercept column.
        y (np.ndarray): (n,) target.

    Returns:
        tuple: (rse, r2, f_stat) as floats. RSS == 0 gives (0.0, 1.0, inf).
    """
    n_samples, n_features = X.shape
    D = np.column_stack(
            (np.ones((n_samples, 1)),
             X)
        )
    w, [rss], _, _ = np.linalg.lstsq(D, y, rcond=None)
    if rss < 1e-15:
        return 0.0, 1.0, np.inf
    tss = np.sum((y - np.mean(y))**2)
    rse = np.sqrt(rss / (n_samples - n_features - 1))
    r2 = 1 - rss/tss
    f = (tss - rss) * (n_samples - n_features - 1) / (rss * n_features)
    
    return float(rse), float(r2), float(f)
