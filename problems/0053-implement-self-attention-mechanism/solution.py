import numpy as np

def compute_qkv(X, W_q, W_k, W_v):
    """Compute Query, Key, Value matrices from input X and weight matrices."""
    Q = np.dot(X, W_q)
    K = np.dot(X, W_k)
    V = np.dot(X, W_v)
    return Q, K, V

def self_attention(Q, K, V):
    """
    Compute scaled dot-product self-attention.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_v)
    
    Returns:
        Attention output of shape (seq_len, d_v)
    """
    nk, dk = K.shape
    scores = np.dot(Q, K.T) / np.sqrt(dk)
    # s_max = np.max(scores, axis=1, keepdims=True)
    attn_weights = np.exp(scores) / np.sum(np.exp(scores), axis=1,keepdims=True)
    c = attn_weights @ V
    return c
