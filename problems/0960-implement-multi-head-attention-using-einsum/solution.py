import numpy as np

def multi_head_attention_einsum(X, W_q, W_k, W_v, W_o, num_heads: int, causal: bool = True):
    """
    Multi-head self-attention computed with numpy.einsum.

    Args:
        X: input array of shape (B, S, d_in)
        W_q, W_k, W_v: projection matrices of shape (d_in, d_out)
        W_o: output projection matrix of shape (d_out, d_out)
        num_heads: number of attention heads (must divide d_out)
        causal: if True, apply a causal mask so position t only attends to <= t

    Returns:
        Nested list of shape (B, S, d_out) representing the attention output.
    """
    X = np.asarray(X, dtype=np.float32)
    W_q = np.asarray(W_q, dtype=np.float32)
    W_k = np.asarray(W_k, dtype=np.float32)
    W_v = np.asarray(W_v, dtype=np.float32)
    W_o = np.asarray(W_o, dtype=np.float32)
    B, S, din = X.shape
    dout = W_q.shape[1]
    dh = dout // num_heads
    if causal:
        causal_mask = np.tri(S, dtype=bool)
    W_qkv = np.concatenate([W_q, W_k, W_v], axis=0).reshape(3, din, dout)
    Q, K, V = np.einsum('bsi, pij->pbsj', X, W_qkv).reshape(3, B, S, num_heads, dh)
    
    # Q :(B, H, S, dh)
    scale = np.sqrt(dh)
    scores = np.einsum('bshd, bthd->bhst', Q, K) / scale 
    if causal:
        scores = np.where(causal_mask, scores, -np.inf)
    smx = np.max(scores, axis=-1, keepdims=True)
    A = np.exp(scores - smx) / np.sum(np.exp(scores - smx), axis=-1, keepdims=True)
    C = np.einsum('bhst, bthd->bshd', A, V).reshape(B, S, -1)
    return np.einsum('bsi, ij->bsj', C, W_o)