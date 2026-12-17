import numpy as np
def activation_derivatives(x: float) -> dict[str, float]:
    """
    Compute the derivatives of Sigmoid, Tanh, and ReLU at a given point x.
    
    Args:
        x: Input value
        
    Returns:
        Dictionary with keys 'sigmoid', 'tanh', 'relu' and their derivative values
    """
    sigma = np.exp(-np.logaddexp(0, -x))
    return {
        'sigmoid': sigma * (1 - sigma),
        'tanh': 1 - np.tanh(x)**2,
        'relu': 1 if x > 0 else 0
    }