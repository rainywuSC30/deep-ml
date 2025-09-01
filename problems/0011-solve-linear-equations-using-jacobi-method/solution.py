"""参考链接： https://blog.csdn.net/ReDreamme/article/details/109002456"""

import numpy as np
def solve_jacobi(A: np.ndarray, b: np.ndarray, k: int) -> list:
    n = A.shape[1]
    D = np.diag(np.diag(A))
    LU = D - A
    X = np.zeros(n)
    for _ in range(k):
        D_inv = np.linalg.inv(D)
        X = np.dot(np.dot(D_inv, LU), X) + np.dot(D_inv, b)
    return X