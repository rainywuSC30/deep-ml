import math

def chi_square_probability(x, k):
    """
    Calculate the probability density of x in a Chi-square distribution
    with k degrees of freedom.
    """
    if x < 0 or k <= 0: return 0
    if k < 2: return math.inf
    gamma_k = math.gamma(k / 2)
    return round(1 / (2 ** (k / 2) * gamma_k) * x **(k / 2 - 1) * math.exp(-x/2), 3)