import numpy as np

def mha_combined_qkv(x, W_qkv, W_out, num_heads):
    """
    Multi-head causal self-attention using a single combined QKV weight matrix.

    Args:
        x: array of shape (batch, num_tokens, d_in)
        W_qkv: array of shape (d_in, 3 * d_out)
        W_out: array of shape (d_out, d_out)
        num_heads: int, number of attention heads (d_out % num_heads == 0)

    Returns:
        Nested list of shape (batch, num_tokens, d_out).
    """
    B, T, din = x.shape
    dout = W_qkv.shape[1] // 3
    H = num_heads
    dh = dout // H
    causal_mask = np.tri(T, dtype=bool)
    # x(b, t, din), w_qkv = (din, 3 * dout)
    proj = x @ W_qkv # [B, T, 3 * dout]
    proj = proj.reshape(B, T, 3, H, dh).transpose(2, 0, 3, 1, 4)
    Q, K, V = proj[0], proj[1], proj[2] # (B, H, T, dh)
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(dh) # (B, H, T, T)
    scores = np.where(causal_mask, scores, -np.inf)
    smx = np.max(scores, axis=-1, keepdims=True)
    A = np.exp(scores - smx) / np.sum(np.exp(scores - smx), axis=-1, keepdims=True)
    # A: (B, H, T, T)
    C = A @ V
    C = C.transpose(0, 2, 1, 3).reshape(B, T, -1)
    return C @ W_out
    
