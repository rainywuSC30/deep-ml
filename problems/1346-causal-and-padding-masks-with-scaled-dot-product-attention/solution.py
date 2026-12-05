import torch
import torch.nn as nn
import torch.nn.functional as F


def attention(q, k, v, key_padding_mask=None, causal=False):
    # TODO: build a single bool attn_mask broadcastable to (B, H, T_q, T_k)
    #       where True means "may attend"
    # TODO: combine the causal lower-triangular mask and the key padding mask
    # TODO: return F.scaled_dot_product_attention(q, k, v, attn_mask=...)
    tq = q.shape[2]
    tk = k.shape[2]
    attn_mask = None
    if key_padding_mask is not None:
        keys_valid = key_padding_mask.to(device=q.device, dtype=torch.bool)
        attn_mask = key_padding_mask[:, None, None, :] # (b, 1, 1, tk)
    if causal:
        pos_q = torch.arange(tq, device=q.device)[:, None]
        pos_k = torch.arange(tk, device=k.device)[None, :]
        causal_mask = pos_k <= pos_q
        if attn_mask is None:
            attn_mask = causal_mask
        else:
            attn_mask = causal_mask & attn_mask
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        
