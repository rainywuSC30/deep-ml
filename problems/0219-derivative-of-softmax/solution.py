import numpy as np
def softmax_derivative(x: list[float]) -> list[list[float]]:
    """
    Compute the Jacobian matrix of the softmax function.
    
    Args:
        x: Input vector of real numbers
        
    Returns:
        Jacobian matrix J where J[i][j] = d(softmax_i)/d(x_j)
    """
    x = np.asarray(x, dtype=np.float32)
    s = np.exp(x) / np.sum(np.exp(x))
    
    return -s[:, None] * s[None, :] + np.diag(s)