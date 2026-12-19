def clip_gradients_by_global_norm(gradients: list[list[float]], max_norm: float) -> list[list[float]]:
    """
    Clip gradients by global norm.
    
    Args:
        gradients: List of gradient arrays
        max_norm: Maximum allowed global norm
    
    Returns:
        List of clipped gradient arrays
    """ 
    norm = 0
    for grad in gradients:
        for x in grad:
            norm += x**2
    if norm == 0:
        return gradients
    c = min(1.0, max_norm / norm**0.5)
    res = [[g * c for g in grad] for grad in gradients]
    return res