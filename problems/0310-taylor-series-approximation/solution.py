import numpy as np
from math import factorial

def taylor_approximation(func_name: str, x: float, n_terms: int) -> float:
    """
    Compute Taylor series approximation for common functions.
    
    Args:
        func_name: Name of function ('exp', 'sin', 'cos')
        x: Point at which to evaluate
        n_terms: Number of terms in the series
    
    Returns:
        Taylor series approximation rounded to 6 decimal places
    """
    k = np.arange(n_terms)
    signs = np.ones(n_terms)
    if func_name == 'exp':
        powers = k
    elif func_name == 'sin':
        powers = 2 * k + 1
        signs = (-1) ** k
    elif func_name == 'cos':
        powers = 2 * k
        signs = (-1) ** k
    coefs = np.array([1 / factorial(p) for p in powers]) * signs
    return np.round(x ** powers @ coefs, 6) 




