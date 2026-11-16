import numpy as np


def pairwise_sq_dists(X, C):
    # TODO: ||x||^2 + ||c||^2 - 2 x.c via one matrix product, clipped at 0
    X_2 = np.sum(X ** 2, axis=1)
    C_2 = np.sum(C ** 2, axis=1)
    
    d = X_2[:, None] + C_2[None, :] - 2 * X @ C.T
    distance = np.maximum(0.0, d)
    return distance


def assign_clusters(X, C):
    # TODO: argmin over centroids
    distance = pairwise_sq_dists(X, C)
    x_to_c = np.argmin(distance, axis=1)
    return x_to_c


def update_centroids(X, labels, C):
    # TODO: mean of each cluster's points; empty clusters keep their centroid
    k = C.shape[0]
    one_hot = (
        labels[:, None] == np.arange(k)[None, :]
    ).astype(float)
    sums = one_hot.T @ X #(k,d)
    counts = np.sum(one_hot, axis=0) #(k,)
    
    new_C = C.copy()
    non_empty = counts > 0
    new_C[non_empty] = (sums[non_empty] / counts[non_empty, None])
    return new_C


def kmeans(X, C0, max_iter=100, tol=1e-6):
    # TODO: iterate until the largest centroid movement < tol; return (C, labels, n_iter)
    n_iter = 0
    C = np.array(C0, dtype=float, copy=True)
    for _ in range(max_iter):
        labels = assign_clusters(X, C)
        C_new = update_centroids(X, labels, C)
        movement = np.linalg.norm(C_new - C, axis=1).max()
        C = C_new 
        n_iter += 1
        if movement < tol:
            break
    labels = assign_clusters(X, C)
    return C, labels, n_iter


def inertia(X, C, labels):
    return np.sum((X - C[labels])**2)
