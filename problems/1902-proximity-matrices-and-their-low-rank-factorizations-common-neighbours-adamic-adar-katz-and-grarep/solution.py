import numpy as np

def proximity(A, kind, beta=0.1):
    d = np.sum(A, axis=1)
    if kind == "common_neighbors":
        return A @ A
    
    if kind == "adamic_adar":
        weights = np.where(d >=2, 1 / np.log(d), 0)
        return (A * weights[None, :]) @ A
    if kind == "katz":
        I = np.eye(A.shape[0])
        return np.linalg.solve(I - beta*A, I) - I

def graph_factorization_loss(A, Z):
    i, j = np.nonzero(A > 0)
    scores = np.sum(Z[i] * Z[j], axis=1)
    return np.sum((A[i, j] - scores) ** 2)

def grarep(A, K, d):
    D = np.diag(np.sum(A, axis=-1)**-1)
    res = []
    DA = D @ A
    P = np.eye(A.shape[0])
    ress, rest = [], []
    for i in range(1, K + 1):
        P = P @ DA
        u, s, v = np.linalg.svd(P)
        zs = u[:, :d] @ np.diag(np.sqrt(s[:d])) 
        zt = v[:d, :].T @ np.diag(np.sqrt(s[:d]))
        for j in range(d):
            if np.max(zs[:, j]) < 0:
                zs *= -1
                zt *= -1
        ress.append(zs)
        rest.append(zt)
    return np.concatenate(ress, axis=1), np.concatenate(rest, axis=1)
