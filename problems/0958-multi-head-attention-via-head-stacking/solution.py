import numpy as np

def multi_head_attention_stack(x, heads):
    """
    Multi-head causal self-attention by stacking single-head attention modules.

    Args:
        x: array-like of shape (B, T, d_in)
        heads: list of H tuples (W_q, W_k, W_v); each weight is shape (d_in, d_head)

    Returns:
        numpy.ndarray of shape (B, T, H * d_head)
    """
    x = np.asarray(x, dtype=np.float32)
    B, T, _ = x.shape
    causal_mask = np.tri(T, dtype=bool)
    attn = []
    for W_q, W_k, W_v in heads:
        W_q = np.asarray(W_q, dtype=np.float32)
        W_k = np.asarray(W_k, dtype=np.float32)
        W_v = np.asarray(W_v, dtype=np.float32)
        dk = W_k.shape[1]
        Q = x @ W_q # (B, T, dh)
        K = x @ W_k
        V = x @ W_v
        scores = Q @ K.swapaxes(-1, -2) / np.sqrt(dk)
        scores = np.where(causal_mask, scores, -np.inf)
        smx = np.max(scores, axis=-1, keepdims=True)
        weights = np.exp(scores - smx) / np.sum(np.exp(scores - smx), axis=-1, keepdims=True)
        c = weights @ V
        attn.append(c)
    attn = np.asarray(attn, dtype=np.float32) # (B, T, dh, H)
    return np.concatenate(attn, axis=-1)
