import math

def beta_distribution_stats(x: float, alpha: float, beta_param: float) -> dict:
    """
    Compute Beta distribution statistics.
    
    Args:
        x: Value at which to evaluate the PDF
        alpha: First shape parameter (alpha > 0)
        beta_param: Second shape parameter (beta > 0)
    
    Returns:
        Dictionary with 'pdf', 'mean', and 'variance'
    """
    def B(alpha, beta):
        return math.gamma(alpha) * math.gamma(beta) / math.gamma(alpha + beta)
    res = {}
    res['pdf'] = (x ** (alpha - 1) * (1 - x) **(beta_param-1)) / B(alpha, beta_param) if 0 < x < 1 else 0
    res['mean'] = alpha / (alpha + beta_param)
    res['variance'] = alpha * beta_param / ((alpha + beta_param)**2 * (alpha + beta_param + 1))
    return res