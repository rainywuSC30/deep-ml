import numpy as np

def LN(x, gamma, beta, eps):
    mu = np.mean(x, axis=-1, keepdims=True)
    sigma2 = np.mean((x - mu)**2, axis=-1, keepdims=True) + eps
    return gamma * (x - mu) / np.sqrt(sigma2) + beta

def transformer_block(x: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray, gamma1: np.ndarray, beta1: np.ndarray, gamma2: np.ndarray, beta2: np.ndarray, mode: str, eps: float = 1e-5) -> np.ndarray:
    """
    Apply a transformer block with two sublayers using either pre-norm or post-norm.
    
    Args:
        x: Input array of shape (seq_len, d_model)
        W1, b1: Weights and bias for first sublayer
        W2, b2: Weights and bias for second sublayer
        gamma1, beta1: LayerNorm params for first normalization
        gamma2, beta2: LayerNorm params for second normalization
        mode: 'pre_norm' or 'post_norm'
        eps: Epsilon for numerical stability
    
    Returns:
        Output array of shape (seq_len, d_model)
    """
    n, d = x.shape 
    if mode != 'pre_norm' and mode != 'post_norm':
        raise ValueError
    if mode == 'pre_norm':
        h = x + LN(x, gamma1, beta1, eps) @ W1 + b1
        y = h + LN(h, gamma2, beta2, eps) @ W2 + b2
    if mode == 'post_norm':
        h = LN(x + x @ W1 + b1, gamma1, beta1, eps)
        y = LN(h + h @ W2 + b2, gamma2, beta2, eps)
    return y
    
    
    