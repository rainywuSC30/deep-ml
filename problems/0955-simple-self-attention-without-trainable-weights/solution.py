import numpy as np

def simple_self_attention(X: list[list[float]]) -> list[list[float]]:
    """
    Compute context vectors using simple self-attention (no trainable weights).

    Args:
        X: Input embeddings of shape (T, d) as a list of lists.

    Returns:
        Context vectors of shape (T, d) as a list of lists.
    """
    
    X = np.asarray(X, dtype=np.float32)
    n, d = X.shape
    Q, K, V = X.copy(), X.copy(), X.copy()
    w = X @ X.T
    max_w = np.max(w, axis=1, keepdims=True)
    alpha = np.exp(w - max_w) / np.sum(np.exp(w - max_w), axis=1, keepdims=True) # (n, n)
    z = alpha @ X
    return z    