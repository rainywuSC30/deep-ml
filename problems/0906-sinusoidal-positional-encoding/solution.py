import math
import torch

def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    # TODO: return a (seq_len, d_model) tensor of sinusoidal positional encodings
    pos = torch.ones((seq_len, d_model))
    pos *= torch.arange(seq_len)[:, None]
    w = torch.tensor([10000**(i//2 / d_model) for i in range(d_model)])
    pos /= w[None, :]
    pos[:, 0::2] = torch.sin(pos[:,0::2])
    pos[:, 1::2] = torch.cos(pos[:,1::2])
    return pos