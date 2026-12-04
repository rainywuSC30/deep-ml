import numpy as np

def scaled_dot_product_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray = None) -> tuple:
    """
    Compute Scaled Dot-Product Attention.
    
    Args:
        Q: Query matrix of shape (seq_len_q, d_k)
        K: Key matrix of shape (seq_len_k, d_k)
        V: Value matrix of shape (seq_len_k, d_v)
        mask: Optional binary mask of shape (seq_len_q, seq_len_k)
    
    Returns:
        Tuple of (output, attention_weights)
    """
    nk, dk = K.shape 
    e = Q @ K.T / np.sqrt(dk)
    if mask is not None:
        e = np.where(mask == 1, e, -np.inf)
    e_max = np.max(e, axis=1, keepdims=True)
    alpha = np.exp(e - e_max) / np.sum(np.exp(e - e_max), axis=1, keepdims=True)
    c = alpha @ V
    return c, alpha