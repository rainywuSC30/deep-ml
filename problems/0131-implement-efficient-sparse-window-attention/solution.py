import numpy as np

def softmax(X): #(n_k,)
    Z = np.exp(X)
    return Z / np.sum(Z)

def sparse_window_attention(Q, K, V, window_size, scale_factor=None):
    l, d = Q.shape
    scale = 1 / np.sqrt(d) if not scale_factor else scale_factor
    res = np.empty((l, Q.shape[1]), dtype=np.result_type(Q, K, V, np.float64))
    for i in range(l):
        left, right = max(0, i - window_size), min(l, i + window_size + 1)
        scores = Q[i, :] @ K[left: right, :].T * scale #(n_k,)
        output = softmax(scores) # (n_k,)
        res[i] = output @ V[left:right, :] # (d_v)
    return res