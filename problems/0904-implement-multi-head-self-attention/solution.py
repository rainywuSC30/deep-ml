import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        # TODO: store d_head, create q/k/v/out projections (all bias=False)
        if num_heads <= 0 or d_model % num_heads:
            raise ValueError
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        # x: (B, T, d_model); mask: (T, T) of 0 and -inf, or None
        # TODO: project, reshape into heads, scaled dot-product, mask, softmax, combine, reshape back, out_proj
        B, T, _ = x.shape
        H = self.num_heads
        dh = self.d_head
        head_shape = (B, T, self.num_heads, self.d_head)
        Q = self.q_proj(x).reshape(head_shape)
        K = self.k_proj(x).reshape(head_shape)
        V = self.v_proj(x).reshape(head_shape)
        
        scores = torch.einsum('bshd, bthd->bhst', Q, K)
        scale = math.sqrt(self.d_head)
        scores /= scale
        if mask is not None:
            scores += mask.to(device=scores.device, dtype=scores.dtype)
        weights = torch.softmax(scores, dim=-1)
        C = torch.einsum('bhst, bthd->bshd', weights, V).reshape(B, T, self.d_model)
        return self.out_proj(C)