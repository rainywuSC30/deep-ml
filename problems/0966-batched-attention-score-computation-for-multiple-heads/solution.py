import numpy as np

def batched_attention_scores(Q, K):
    """
    Compute scaled dot-product attention scores for batched multi-head input.

    Args:
        Q: numpy array of shape (batch, num_heads, seq_len, head_dim)
        K: numpy array of shape (batch, num_heads, seq_len, head_dim)

    Returns:
        Nested list of shape (batch, num_heads, seq_len, seq_len)
    """
    B, H, L, dh = Q.shape
    scale = np.sqrt(dh)
    scores = Q @ K.swapaxes(-1, -2) / scale
    return scores
