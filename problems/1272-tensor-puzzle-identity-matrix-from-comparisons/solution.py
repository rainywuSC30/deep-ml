import numpy as np

def eye(n: int) -> np.ndarray:
    """n x n identity matrix without np.eye."""
    a = np.arange(n)
    b = np.arange(n)
    return np.where(a[:, None] == b[None, :], 1, 0) 
