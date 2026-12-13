import numpy as np


def sample_neighbors(neighbors, num_samples, rng):
    # TODO: all neighbours (sorted) if few enough, else rng.choice without replacement, sorted
    if num_samples is None or len(neighbors) <= num_samples:
        return sorted(neighbors)
    return sorted(rng.choice(neighbors, size=num_samples, replace=False))

def sampled_neighbor_lists(adj_list, num_samples, rng):
    return [sample_neighbors(adj_list[x], num_samples, rng) for x in range(len(adj_list))]

def mean_aggregator(X, neighbor_lists):
    # TODO: mean of neighbour rows, zeros when empty
    res = np.zeros_like(X, dtype=np.float64)
    for i, neighbors in enumerate(neighbor_lists):
        if len(neighbors) > 0:
            res[i] = (np.mean(X[neighbors], axis=0))
    return res

def pool_aggregator(X, neighbor_lists, W_pool, b_pool):
    # TODO: elementwise max over neighbours of relu(X[j] @ W_pool + b_pool), zeros when empty
    res = np.zeros((X.shape[0], W_pool.shape[1]), dtype=np.float64)
    for i, neighbors in enumerate(neighbor_lists):
        if len(neighbors) > 0:
            res[i] = np.max(np.maximum(0, X[neighbors] @ W_pool + b_pool), axis=0)
    return res

def sage_layer(X, neighbor_lists, W_self, W_neigh, aggregator="mean", W_pool=None, b_pool=None, normalize=True):
    # TODO: relu(X @ W_self + N @ W_neigh), then L2-normalize rows (zero rows stay zero)
    if aggregator == 'mean':
        N = mean_aggregator(X, neighbor_lists)
    else:
        N = pool_aggregator(X, neighbor_lists, W_pool, b_pool)
    H = np.maximum(0, X @ W_self + N @ W_neigh)
    if normalize:
        H = np.divide(
            H,
            np.linalg.norm(H, axis=1, keepdims=True),
            out=np.zeros_like(H),
            where=H > 0
        )
    return H




