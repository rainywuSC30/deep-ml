from collections import Counter
import math
def phi_corr(x: list[int], y: list[int]) -> float:
    """
    Calculate the Phi coefficient between two binary variables.

    Args:
    x (list[int]): A list of binary values (0 or 1).
    y (list[int]): A list of binary values (0 or 1).

    Returns:
    float: The Phi coefficient rounded to 4 decimal places.
    """
    cnt = Counter(zip(x, y))
    denominator = math.sqrt((cnt[(1, 0)] + cnt[(1, 1)]) * (cnt[(0, 0)] + cnt[(0, 1)]) * (cnt[(0, 1)] + cnt[(1, 1)]) * (cnt[(0, 0)] + cnt[(1, 0)]))  
    if denominator == 0:return 0.0
    phi = (cnt[(1, 1)] * cnt[(0, 0)] - cnt[(1, 0)]*cnt[(0, 1)]) / denominator  
    return phi