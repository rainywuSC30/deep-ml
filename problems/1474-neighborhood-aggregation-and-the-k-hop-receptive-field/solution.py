import numpy as np


def mean_aggregate(A, X):
    # TODO: row i = mean of X over the neighbours of i; zero row when no neighbours
    D = np.sum(A, axis=1)
    weights = np.divide(1, D, out=np.zeros_like(D, dtype=np.float64), where=D>0)
    return A @ X * weights[:, None]

def propagate(A, X, k, include_self=True):
    # TODO: k rounds of mean_aggregate, on A + I when include_self
    if include_self:
        A = A + np.diag(np.ones(A.shape[0]))
    if k == 0: return X
    for _ in range(k):
        X = mean_aggregate(A, X)
    return X

def k_hop_neighborhood(A, node, k):
    # TODO: sorted list of nodes within k hops, including node
    res = {node}
    frontier = {node}
    for _ in range(k):
        nxt = set()
        for i in frontier:
            nxt.update(np.flatnonzero(A[i]))
        frontier = nxt - res
        if not frontier:
            break
        res.update(frontier)
    return sorted(res)

def hop_counts(A, node, K):
    res = []
    for k in range(K + 1):
        res.append(len(k_hop_neighborhood(A, node, k)))
    return res
