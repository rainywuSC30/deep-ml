import numpy as np


def block_diagonal(mats):
    sizes = [len(mat) for mat in mats]
    N = np.sum(sizes)
    res = np.zeros((N, N))
    offset = 0
    for A in mats:
        n = A.shape[0]
        res[offset: offset + n, offset: offset + n] = A 
        offset += n 
    return res


def batch_graphs(adjs, feats):
    # TODO: return (A_block_diagonal, X_stacked, batch_vector)
    A = block_diagonal(adjs)
    X = np.concatenate(feats, axis=0)
    batch = np.repeat(np.arange(len(adjs)), [len(g) for g in adjs])
    return A, X, batch

def readout(H, batch, mode="sum"):
    # TODO: (num_graphs, d) with sum / mean / max per graph
    G = np.max(batch) + 1
    d = H.shape[-1]
    res = []
    for i in range(max(batch) + 1):
        nodes = H[batch == i]
        if mode == 'sum':
            res.append(nodes.sum(axis=0))
        elif mode == 'mean':
            res.append(nodes.mean(axis=0))
        elif mode == 'max':
            res.append(nodes.max(axis=0))
    return np.stack(res, axis=0)

def unbatch(H, batch):
    res = []
    for i in range(np.max(batch) + 1):
        res.append(H[batch == i])
    return res



