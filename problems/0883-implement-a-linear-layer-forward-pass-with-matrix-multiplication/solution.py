import torch
import torch.nn as nn 

def linear_forward(x: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # TODO: implement y = x W^T + b using PyTorch ops
    return torch.nn.functional.linear(x, W, b)
