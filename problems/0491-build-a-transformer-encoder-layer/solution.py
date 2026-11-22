import numpy as np

def softmax(X):
    Z = X - np.max(X, axis=-1, keepdims=True)
    Z = np.exp(Z)
    return Z / np.sum(Z, axis=-1, keepdims=True)
    
def layernorm(X, gamma, beta, eps):
    mu = np.mean(X, axis=-1, keepdims=True)
    variance = np.mean((X - mu)**2, axis=-1, keepdims=True)
    X = gamma * (X - mu) / np.sqrt(variance + eps) + beta
    return X

def transformer_encoder_layer(X: np.ndarray, weights: dict, num_heads: int, eps: float = 1e-5) -> np.ndarray:
    """
    Forward pass of a single Transformer Encoder Layer.

    Args:
        X: Input tensor of shape (batch_size, seq_len, d_model)
        weights: Dictionary containing all weight matrices and normalization parameters
        num_heads: Number of attention heads
        eps: Epsilon for layer normalization

    Returns:
        Output tensor of shape (batch_size, seq_len, d_model)
    """
    b, l, d_model = X.shape
    h = num_heads
    W_q, W_k, W_v, W_o = weights['W_q'], weights['W_k'], weights['W_v'], weights['W_o']
    Q, K, V = X @ W_q, X @ W_k, X @ W_v
    d_h = d_model // h
    Q = Q.reshape(b, l, h, d_h).transpose(0, 2, 1, 3) # (b, h, l, d_h)
    K = K.reshape(b, l, h, d_h).transpose(0, 2, 1, 3)
    V = V.reshape(b, l, h, d_h).transpose(0, 2, 1, 3)  
    H = softmax(Q @ K.swapaxes(-2, -1) / np.sqrt(d_h)) @ V # (b, h, l, d_h)
    attn_out = H.transpose(0, 2, 1, 3).reshape(b, l, -1) @ W_o + X # (b, l, d_model)
    gamma1, beta1 = weights['gamma1'], weights['beta1']
    attn_out = layernorm(attn_out, gamma1, beta1, eps)
    w1, b1 = weights["W1"], weights["b1"]
    w2, b2 = weights["W2"], weights["b2"]
    
    hidden = np.maximum(attn_out @ w1 + b1, 0) # relu (b,l,d_ff)
    ffn_out = hidden @ w2 + b2 #(b, l, d_model)
    
    gamma2, beta2 = weights['gamma2'], weights['beta2']
    return layernorm(attn_out + ffn_out, gamma2, beta2, eps)
    
    