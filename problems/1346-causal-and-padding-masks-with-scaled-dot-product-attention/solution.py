import torch
import torch.nn.functional as F


def attention(q, k, v, key_padding_mask=None, causal=False):
    t_q = q.size(-2)
    t_k = k.size(-2)
    attn_mask = None

    if key_padding_mask is not None:
        key_is_valid = key_padding_mask.to(device=q.device, dtype=torch.bool)
        attn_mask = key_is_valid[:, None, None, :]  # (B, 1, 1, T_k)

    if causal:
        query_pos = torch.arange(t_q, device=q.device)[:, None]
        key_pos = torch.arange(t_k, device=q.device)[None, :]
        causal_mask = key_pos <= query_pos  # (T_q, T_k)

        if attn_mask is None:
            attn_mask = causal_mask
        else:
            attn_mask = attn_mask & causal_mask  # (B, 1, T_q, T_k)

    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)