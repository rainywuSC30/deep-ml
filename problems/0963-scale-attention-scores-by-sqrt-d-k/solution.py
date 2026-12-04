import numpy as np

def scaled_attention_weights(Q: np.ndarray, K: np.ndarray) -> list:
    """
    Compute scaled dot-product attention weights.

    Args:
        Q: (n_q, d_k) query matrix
        K: (n_k, d_k) key matrix

    Returns:
        Attention weights of shape (n_q, n_k) as a nested list,
        each entry rounded to 4 decimal places.
    """
    nk, dk = K.shape
    e = (Q @ K.T) / np.sqrt(dk)
    e_max = np.max(e, axis=1, keepdims=True)
    res = np.exp(e - e_max) / np.sum(np.exp(e - e_max), axis=1)
    return res
    
