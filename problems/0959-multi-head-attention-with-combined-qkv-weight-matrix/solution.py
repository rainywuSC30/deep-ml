import numpy as np


def mha_combined_qkv(x, W_qkv, W_out, num_heads):
    """Compute causal multi-head self-attention and return a nested list."""
    x = np.asarray(x)
    W_qkv = np.asarray(W_qkv)
    W_out = np.asarray(W_out)

    batch_size, num_tokens, _ = x.shape
    d_out = W_qkv.shape[1] // 3
    d_head = d_out // num_heads

    # 投影列顺序：[所有头的 Q | 所有头的 K | 所有头的 V]
    qkv = (x @ W_qkv).reshape(batch_size, num_tokens, 3, num_heads, d_head)
    Q, K, V = qkv.transpose(2, 0, 3, 1, 4)  # 各为 (B, H, T, d_head)

    scores = (Q @ K.swapaxes(-1, -2)) / np.sqrt(d_head)  # (B, H, T, T)
    causal_mask = np.tri(num_tokens, dtype=bool)
    scores = np.where(causal_mask, scores, -np.inf)

    shifted_scores = scores - scores.max(axis=-1, keepdims=True)
    exp_scores = np.exp(shifted_scores)
    weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)

    context = weights @ V  # (B, H, T, d_head)
    combined = context.transpose(0, 2, 1, 3).reshape(
        batch_size, num_tokens, d_out
    )

    return (combined @ W_out).tolist()