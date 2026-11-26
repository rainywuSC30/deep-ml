from typing import Callable
import numpy as np 
def newtons_method_optimization(
    gradient_func: Callable[[list[float]], list[float]],
    hessian_func: Callable[[list[float]], list[list[float]]],
    x0: list[float],
    tol: float = 1e-6,
    max_iter: int = 100
) -> list[float]:
    """
    Find the minimum of a function using Newton's method.
    
    Args:
        gradient_func: Function that returns gradient vector at a point
        hessian_func: Function that returns Hessian matrix at a point
        x0: Initial guess (list of coordinates)
        tol: Convergence tolerance for gradient norm
        max_iter: Maximum number of iterations
        
    Returns:
        The point that minimizes the function
    """
    for _ in range(max_iter):
        g = gradient_func(x0)
        H = hessian_func(x0)
        if  np.linalg.norm(g) < tol: break
        step = np.linalg.solve(H, g)
        x0 -= step
    return x0