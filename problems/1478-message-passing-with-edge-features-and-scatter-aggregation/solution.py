import numpy as np


def scatter_sum(M, index, n):
    # TODO: rows of M summed into their index; use np.add.at
    d = M.shape[1]
    res = np.zeros((n, d))
    np.add.at(res, index, M)
    return res

def scatter_mean(M, index, n):
    d = M.shape[1]
    rows = np.zeros((n, d), dtype=np.float64)
    np.add.at(rows, index, M)
    counts = np.bincount(index, minlength=n)[:, None]
    mean = np.divide(rows, counts, out=np.zeros_like(rows), where=counts>0)
    return mean

def edge_messages(X, E, edge_index, W_node, W_edge, b):
    # TODO: relu(X[src] @ W_node + E @ W_edge + b), one row per edge
    src = edge_index[0, :]
    return np.maximum(0, X[src] @ W_node + E @ W_edge + b)


def to_undirected(edge_index, E):
    # TODO: append reversed edges with the same features
    edge_index = np.concatenate([edge_index.copy(), edge_index[[1, 0]]], axis=1)
    E = np.concatenate([E, E], axis=0)
    return edge_index, E

def mpnn_layer(X, E, edge_index, W_node, W_edge, b, W_self, W_agg, aggregate="sum"):
    # TODO: messages -> scatter to destinations -> relu(X @ W_self + agg @ W_agg)
    n = X.shape[0]
    dst = edge_index[1]
    agg = edge_messages(X, E, edge_index, W_node, W_edge, b)
    if aggregate == 'sum':
        agg = scatter_sum(agg, dst, n)
    else:
        agg = scatter_mean(agg, dst, n)
    return np.maximum(0, X @ W_self + agg @ W_agg)
