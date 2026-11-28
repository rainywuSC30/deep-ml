import numpy as np

def compute_chain_rule_gradient(functions: list[str], x: float) -> float:
    """
    Compute derivative of composite functions using chain rule.
    
    Args:
        functions: List of function names (applied right to left)
                  Available: 'square', 'sin', 'exp', 'log'
        x: Point at which to evaluate derivative
    
    Returns:
        Derivative value at x
    
    Example:
        ['sin', 'square'] represents sin(x²)
        ['exp', 'sin', 'square'] represents exp(sin(x²))
    """
    ops = {
        'sin': (np.sin, np.cos),
        'square': (np.square, lambda x: 2 * x),
        'exp': (np.exp, np.exp),
        'log': (np.log, lambda x: 1 / x)
    }
    res = 1
    for f in functions[::-1]:
        func, derivative = ops[f]
        res *= derivative(x)
        x = func(x)
    return res