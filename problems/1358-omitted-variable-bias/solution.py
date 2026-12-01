import numpy as np


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares with an intercept.

    Args:
        X (np.ndarray): (n, p) design matrix without an intercept column.
        y (np.ndarray): (n,) target.

    Returns:
        np.ndarray: (p + 1,) coefficients, intercept first.
    """
    n, p = X.shape
    D = np.column_stack((np.ones((n, 1)), X))
    w, _, _, _ = np.linalg.lstsq(D, y, rcond=None)
    return w


def omitted_variable_bias(X: np.ndarray, y: np.ndarray, omit_idx: int) -> tuple:
    """Return (full_kept, short, bias) for a two-column X."""
    keep_idx = 1 - omit_idx
    full_kept = ols(X, y)[keep_idx + 1]
    short = ols(X[:, [keep_idx]], y)[1]
    bias = short - full_kept
    return float(full_kept), float(short), float(bias)