import numpy as np


def causal_mask_attention(attn_weights: np.ndarray, method: str = "tril") -> list:
    weights = np.asarray(attn_weights, dtype=np.float64)

    if method == "tril":
        masked = np.tril(weights)
    elif method == "triu":
        blocked = np.triu(np.ones_like(weights, dtype=bool), k=1)
        masked = np.where(blocked, 0.0, weights)
    else:
        raise ValueError("method must be 'tril' or 'triu'")

    normalized = masked / masked.sum(axis=-1, keepdims=True)
    return np.round(normalized, 6).tolist()