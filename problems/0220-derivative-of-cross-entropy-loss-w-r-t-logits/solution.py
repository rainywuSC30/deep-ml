import numpy as np
def cross_entropy_derivative(logits: list[float], target: int) -> list[float]:
    """
    Compute the derivative of cross-entropy loss with respect to logits.
    
    Args:
        logits: Raw model outputs (before softmax)
        target: Index of the true class (0-indexed)
        
    Returns:
        Gradient vector where gradient[i] = dL/d(logits[i])
    """
    logits = np.asarray(logits, dtype=np.float32)
    n = logits.shape[0]
    p = np.exp(logits) / np.sum(np.exp(logits))
    y_onehot = np.zeros(n)
    y_onehot[target] = 1
    return p - y_onehot