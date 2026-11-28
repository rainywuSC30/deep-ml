import numpy as np

def quotient_rule_derivative(g_coeffs: list, h_coeffs: list, x: float) -> float:
    """
    Compute the derivative of f(x) = g(x)/h(x) at point x using the quotient rule.
    
    Args:
        g_coeffs: Coefficients of numerator polynomial in descending order
        h_coeffs: Coefficients of denominator polynomial in descending order
        x: Point at which to evaluate the derivative
        
    Returns:
        The derivative value f'(x)
    """
    gx, dgx, hx, dhx = 0, 0, 0, 0
    for k, c in enumerate(h_coeffs[::-1]):
        if c == 0: continue
        hx += x**k * c
        if k > 0:
            dhx += c * k * x**(k-1)
    for k, c in enumerate(g_coeffs[::-1]):
            if c == 0: continue
            gx += x**k * c
            if k > 0:
                dgx += c * k * x**(k-1)
    return (dgx * hx - dhx * gx) / (hx**2)
        