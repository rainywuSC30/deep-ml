import numpy as np

def attention_dropout(attn_weights, values, dropout_rate, mask):
    """Apply dropout mask to attention weights and compute context vectors."""
    attn_weights = np.asarray(attn_weights, dtype=np.float16)
    values = np.asarray(values)
    mask = np.asarray(mask)
    return attn_weights * (mask / (1 - dropout_rate)) @ values
