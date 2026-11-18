import numpy as np

def global_avg_pool(x: np.ndarray) -> np.ndarray:
    H, W, C = x.shape
    res = np.sum(np.sum(x,axis=1), axis=0)
    return res / (H * W)