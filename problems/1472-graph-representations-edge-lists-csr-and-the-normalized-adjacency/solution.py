import numpy as np


def edge_list_to_adjacency(edges, n, undirected=True):
    # TODO: (n, n) float matrix with a 1.0 for every edge (both directions if undirected)
    vis = set()
    A = np.zeros((n, n), dtype=np.float32)
    for u, v in edges:
        if (u, v) in vis:
            continue
        vis.add((u, v))
        if undirected: A[u, v] = A[v, u] = 1.0
        else: A[u, v] = 1.0
    return A

def degrees(A):
    return np.sum(A, axis=1)


def adjacency_to_csr(A):
    # TODO: return (indptr, indices) with neighbours of node i at indices[indptr[i]:indptr[i+1]]
    rows, cols = np.nonzero(A)
    row_ptrs = [0] + np.cumsum(np.count_nonzero(A, axis=1)).tolist()
    return np.asarray(row_ptrs, dtype=np.int32), np.asarray(cols, dtype=np.int32)
    


def normalized_adjacency(A, add_self_loops=True, mode="sym"):
    # TODO: D^-1/2 A D^-1/2 or D^-1 A after optional self-loops; zero-degree rows stay zero
    if add_self_loops:
        A = A + np.eye(A.shape[0])
    D = np.diag(degrees(A))
    scale = np.zeros_like(D)
    if mode == 'sym':
        np.divide(1, D**0.5, out=scale, where=D > 0)
        return scale @ A @ scale
    if mode == 'rw':
        np.divide(1, D**1, out=scale, where=D > 0)
        return scale @ A


def num_walks(A, k):
    if k < 0:
        raise ValueError("k must be non-negative")
    if k == 0:
        return np.eye(A.shape[0], dtype=A.dtype)

    base = A
    for _ in range(k - 1):
        A = A @ base
    return A
        
