import numpy as np
def transform_basis(B: list[list[int]], C: list[list[int]]) -> list[list[float]]:
    B = np.asarray(B, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    P = np.linalg.inv(C) @ B
    return P