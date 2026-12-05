import numpy as np


def cross_attention(decoder_x, encoder_out, W_q, W_k, W_v, src_pad_mask=None):
    """
    Encoder-decoder attention: queries from decoder states, keys and values from encoder output.

    decoder_x:    (tgt_len, d_model)
    encoder_out:  (src_len, d_model)
    W_q, W_k:     (d_model, d_k)
    W_v:          (d_model, d_v)
    src_pad_mask: optional (src_len,) boolean / 0-1 array, True or 1 at padded source positions

    Returns (output, weights) with shapes (tgt_len, d_v) and (tgt_len, src_len).
    Masked source positions must have weight exactly 0.
    """
    dk = W_k.shape[1]
    Q = np.einsum('bi, ij->bj', decoder_x, W_q)
    K = np.einsum('bi, ij->bj', encoder_out, W_k)
    V = np.einsum('bi, ij->bj', encoder_out, W_v)
    scale = np.sqrt(dk)
    scores = np.einsum('bi, ti->bt', Q, K) / scale
    if src_pad_mask is not None:
        scores = np.where(src_pad_mask, -np.inf, scores)
    smx = np.max(scores, axis=-1, keepdims=True)
    attn_weights = np.exp(scores - smx) / np.sum(np.exp(scores - smx), axis=-1, keepdims=True)
    context = np.einsum('st, ti->si', attn_weights, V)
    return context, attn_weights
    