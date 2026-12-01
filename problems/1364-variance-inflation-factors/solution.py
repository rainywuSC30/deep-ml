import numpy as np

def regress(X, y):
    n_samples, n_features = X.shape
    D = np.column_stack((np.ones((n_samples, 1)), X))
    w, [rss], _, _ = np.linalg.lstsq(D, y, rcond=None)
    tss = np.sum((y - np.mean(y))**2)
    return 1 - rss / tss if tss > 0 else np.inf

def variance_inflation_factors(X: np.ndarray) -> np.ndarray:
    """VIF for each column of X, from an auxiliary regression on the other columns.

    Args:
        X (np.ndarray): (n, p) design matrix without an intercept column.

    Returns:
        np.ndarray: (p,) variance inflation factors.
    """
    n, p = X.shape
    if p == 1:
        return [1]
    R = np.array([regress(np.column_stack((X[:, :i],X[:, i+1:])), X[:, i]) for i in range(p)])
    
    vif = np.divide(
        1,
        1 - R,
        out=np.full(p, np.inf),
        where= R != 1
    )
    return vif
