import numpy as np


def normalized_laplacian(A):
    A = np.asarray(A, dtype=float)
    degree = A.sum(axis=1)
    inv_sqrt = np.divide(
        1.0,
        np.sqrt(degree),
        out=np.zeros_like(degree),
        where=degree > 0,
    )
    return np.eye(A.shape[0]) - inv_sqrt[:, None] * A * inv_sqrt[None, :]


def scaled_laplacian(A, lam_max=None):
    L = normalized_laplacian(A)
    if lam_max is None:
        lam_max = np.linalg.eigvalsh(L)[-1]
    return 2.0 * L / lam_max - np.eye(L.shape[0])


def chebyshev_basis(L_tilde, X, K):
    terms = [X]
    if K >= 1:
        terms.append(L_tilde @ X)

    for _ in range(1, K):
        terms.append(2.0 * (L_tilde @ terms[-1]) - terms[-2])

    return terms


def chebyshev_filter(L_tilde, X, thetas):
    terms = chebyshev_basis(L_tilde, X, len(thetas) - 1)
    result = thetas[0] * terms[0]

    for theta, term in zip(thetas[1:], terms[1:]):
        result = result + theta * term

    return result


def filter_gain(thetas, lam, lam_max=2.0):
    s = 2.0 * np.asarray(lam, dtype=float) / lam_max - 1.0

    t_prev = np.ones_like(s)  # T_0(s)
    gain = thetas[0] * t_prev
    if len(thetas) == 1:
        return gain

    t_curr = s  # T_1(s)
    gain = gain + thetas[1] * t_curr

    for theta in thetas[2:]:
        t_next = 2.0 * s * t_curr - t_prev
        gain = gain + theta * t_next
        t_prev, t_curr = t_curr, t_next

    return gain


def exact_spectral_filter(A, X, thetas, lam_max=None):
    L = normalized_laplacian(A)
    eigenvalues, U = np.linalg.eigh(L)
    if lam_max is None:
        lam_max = eigenvalues[-1]

    gains = filter_gain(thetas, eigenvalues, lam_max)
    return (U * gains) @ (U.T @ X)