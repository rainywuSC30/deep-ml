# --- cell 1 ---
import numpy as np

def activation(X):
    '''
    Apply an activation function element-wise.
    
    Args:
        x: numpy array of any shape (raw neuron outputs)
    
    Returns:
        numpy array of same shape (activated outputs)
    
    Requirements:
        - Must be non-linear (not just returning x)
        - Must work on arrays of any shape
        - Must be deterministic
    '''
    # TODO: Implement your activation function
    alpha = 0.01
    mask = X > 0
    res = np.zeros_like(X, dtype=np.float32)
    res[mask] = X[mask]
    res[~mask] = alpha * X[~mask]
    return res