import numpy as np


def laplacian(A, normalized=True):
    D = np.diag(np.sum(A, axis=1))
    L = D - A
    if normalized:
        scale = np.divide(1, D**0.5, out=np.zeros_like(D, dtype=np.float64) ,where=D>0)
        return np.eye(A.shape[0]) - scale @ A @ scale
    return L

def canonical_sign(U):
    # TODO: flip each column so its first non-negligible entry is positive
    res = U.copy()
    for j in range(res.shape[1]):
        for i in range(res.shape[0]):
            if -1e-8 <= res[i, j] <= 1e-8:
                continue
            if res[i, j] < -1e-8:
                res[:, j] *= -1
            break
    return res


def laplacian_pe(A, k, normalized=True):
    # TODO: skip eigenvalues < 1e-8, take the next k eigenvectors, canonical signs; return (eigenvalues, P)
    L = laplacian(A, normalized)
    eigenvalues, eigenvectors = np.linalg.eigh(L) 
    mask = np.abs(eigenvalues) > 1e-8
    eigenvalues = eigenvalues[mask][:k]
    P = canonical_sign(eigenvectors[:, mask][:, :k])
    return eigenvalues, P


def pe_distances(P):
    return np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)


def random_sign_flip(P, signs):
    return P * signs
