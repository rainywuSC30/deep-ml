import numpy as np


def multi_head_attention_stack(x, heads):
    x = np.asarray(x, dtype=np.float32)
    B, T, _ = x.shape
    H = len(heads)
    d_head = np.asarray(heads[0][0]).shape[1]

    # 列顺序是 [所有头的 Q | 所有头的 K | 所有头的 V]
    W_qkv = np.concatenate(
        [heads[h][projection] for projection in range(3) for h in range(H)],
        axis=1,
    ).astype(np.float32)

    qkv = x @ W_qkv
    qkv = qkv.reshape(B, T, 3, H, d_head)
    Q, K, V = qkv.transpose(2, 0, 3, 1, 4)  # 各为 (B, H, T, d_head)

    scores = (Q @ K.swapaxes(-1, -2)) / np.sqrt(np.float32(d_head))
    causal_mask = np.tri(T, dtype=bool)
    scores = np.where(causal_mask, scores, -np.inf)

    exp_scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)
    context = weights @ V  # (B, H, T, d_head)

    return context.transpose(0, 2, 1, 3).reshape(B, T, H * d_head)