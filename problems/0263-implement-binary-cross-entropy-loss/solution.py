import numpy as np 
def binary_cross_entropy(y_true: list[float], y_pred: list[float], epsilon: float = 1e-15) -> float:
    """
    Compute binary cross-entropy loss.
    
    Args:
        y_true: True binary labels (0 or 1)
        y_pred: Predicted probabilities (between 0 and 1)
        epsilon: Small value for numerical stability
    
    Returns:
        Mean binary cross-entropy loss
    """
    # Your code here
    bce = 0
    for i, p in zip(y_true, y_pred):
        if i == 0:
            bce += 1 * np.log(1 - np.clip(p, epsilon, 1 - epsilon))
        elif i == 1:
            bce += 1 * np.log(np.clip(p, epsilon, 1 - epsilon))
    return -bce / len(y_pred)

