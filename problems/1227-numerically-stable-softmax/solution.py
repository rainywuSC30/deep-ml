import torch

def softmax(t, dim):
    """Numerically stable softmax along dim.

    Args:
        t (torch.Tensor): input tensor
        dim (int): dimension along which to apply softmax

    Returns:
        torch.Tensor: tensor of same shape as t; slices along dim sum to 1
    """
    # TODO: subtract max along dim, exp, then normalize
    t_max, _ = torch.max(t, dim=dim, keepdim=True)
    return torch.exp(t - t_max) / torch.sum(torch.exp(t - t_max), dim=dim, keepdims=True)
