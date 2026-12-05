import numpy as np

def batched_causal_self_attention(X, W_query, W_key, W_value):
    """
    Batched causal self-attention.

    Args:
        X: nested list of shape (B, T, d_in)
        W_query, W_key, W_value: nested lists of shape (d_in, d_out)

    Returns:
        Nested list of shape (B, T, d_out) -- the context vectors.
    """
    X = np.asarray(X, dtype=np.float32)
    B, T, din = X.shape 
    Q = np.einsum('bti,ij->btj', X, W_query)
    K = np.einsum('bti,ij->btj', X, W_key)
    V = np.einsum('bti,ij->btj', X, W_value) # (B, T, dout)
    dk = Q.shape[-1]
    scores = np.einsum('bsi, bti->bst', Q, K) / np.sqrt(dk)
    smx = np.max(scores, axis=-1, keepdims=True)
    causal_mask = np.tri(T, dtype=bool)
    scores = np.where(causal_mask, scores, -np.inf)
    a = np.exp(scores - smx) / np.sum(np.exp(scores - smx), axis=-1, keepdims=True)
    return np.einsum('bst, bti->bsi', a, V)