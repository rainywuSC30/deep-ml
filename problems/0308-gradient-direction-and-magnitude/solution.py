import numpy as np

def gradient_direction_magnitude(gradient: list) -> dict:
    """
    Calculate the magnitude and direction of a gradient vector.
    
    Args:
        gradient: A list representing the gradient vector
    
    Returns:
        Dictionary containing:
        - magnitude: The L2 norm of the gradient
        - direction: Unit vector in direction of steepest ascent
        - descent_direction: Unit vector in direction of steepest descent
    """
    gradient = np.asarray(gradient, dtype=np.float64)
    res = {}
    res['magnitude'] = np.linalg.norm(gradient)
    res['direction'] = gradient / res['magnitude'] if res['magnitude'] > 0 else np.zeros_like(gradient)
    res['descent_direction'] = -res['direction']
    return res