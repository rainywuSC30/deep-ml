import numpy as np

def jacobian_matrix(f, x: list[float], h: float = 1e-5) -> list[list[float]]:
    """
    Compute the Jacobian matrix using numerical differentiation.
    
    Args:
        f: Function that takes a list and returns a list
        x: Point at which to evaluate the Jacobian
        h: Step size for finite differences
    
    Returns:
        Jacobian matrix as list of lists
    """
    x = np.asarray(x, dtype=np.float64)
    res = []
    for i in range(x.shape[0]):
        step = np.zeros_like(x)
        step[i] = h
        f1 = np.asarray(f(x + step), dtype=np.float64)
        f2 = np.asarray(f(x - step), dtype=np.float64)
        res.append((f1 - f2) / (2 * h))
    return np.column_stack(res)