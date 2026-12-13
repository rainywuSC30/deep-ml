import numpy as np


def leaky_relu(x, slope=0.2):
    return np.where(x > 0, x, slope * x)


def attention_logits(H, a_src, a_dst, slope=0.2):
    # TODO: (n, n) matrix of leaky_relu(H[i] @ a_src + H[j] @ a_dst)
    left = H @ a_src
    right = H @ a_dst
    return leaky_relu(left[:, None] + right[None, :], slope)

def masked_softmax(E, mask):
    # TODO: row-wise softmax over masked entries only; zeros elsewhere
    res = np.zeros_like(E, dtype=np.float64)
    for i in range(E.shape[0]):
        res[i] = np.where(mask[i] > 0, E[i], -np.inf)
        smx = np.max(res[i])
        res[i] = np.exp(res[i] - smx) / np.sum(np.exp(res[i] - smx))
    return res

def gat_layer(A, X, W, a_src, a_dst, slope=0.2):
    # TODO: H = X @ W; mask = A + I > 0; alpha = masked softmax of the logits; return (alpha, alpha @ H)
    H = X @ W 
    mask = A + np.eye(A.shape[0]) > 0
    logits = attention_logits(H, a_src, a_dst, slope)
    alpha = masked_softmax(logits, mask)
    return alpha, alpha @ H 


def multi_head_gat(A, X, Ws, a_srcs, a_dsts, concat=True, slope=0.2):
    res = []
    n_heads = len(a_srcs)
    for w, a_src, a_dst in zip(Ws, a_srcs, a_dsts):
        res.append(gat_layer(A, X, w, a_src, a_dst, slope)[1])
    if concat:
        return np.concatenate(res, axis=-1)
    else:
        return np.stack(res, axis=0).mean(axis=0)