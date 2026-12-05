import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    # TODO: normalize over the last dim, then affine-transform with gamma and beta
    mu = torch.mean(x, dim=-1, keepdim=True)
    sigma2 = torch.mean((x - mu)**2, dim=-1, keepdim=True) + eps
    return gamma * (x - mu) / (torch.sqrt(sigma2)) + beta