import numpy as np

def ReLU(x):
    return np.maximum(0, x)

def residual_block(x: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    return ReLU(x + w2 @ ReLU(w1 @ x))
