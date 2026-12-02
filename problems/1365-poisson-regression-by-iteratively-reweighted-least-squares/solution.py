import numpy as np


def fit_poisson_irls(X: np.ndarray, y: np.ndarray, n_iter: int) -> np.ndarray:
    """Fit log(lambda) = D @ beta by iteratively reweighted least squares.

    Args:
        X (np.ndarray): (n, p) design matrix without an intercept column.
        y (np.ndarray): (n,) non-negative counts.
        n_iter (int): number of IRLS iterations, starting from beta = 0.

    Returns:
        np.ndarray: (p + 1,) coefficients, intercept first.
    """
    n, d = X.shape
    D = np.column_stack((np.ones((n, 1)), X)) # (n, d)
    beta = np.zeros(d + 1)
    w = np.ones(n)
    for _ in range(n_iter):
        eta = D @ beta # (n,)
        mu = np.exp(eta) 
        z = eta + (y - mu) / mu #(n, )
        w = mu # (n,)
        W = np.diag(w) # (n, n)
        beta = np.linalg.solve(D.T @ W @ D, D.T @ W @ z) # (d,)
    return beta
