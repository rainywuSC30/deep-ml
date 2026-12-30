import numpy as np

def weighted_importance_sampling(returns: list, target_probs: list, behavior_probs: list) -> tuple:
    """
    Compute ordinary and weighted importance sampling estimates.

    Args:
        returns: List of episode returns (floats), one per episode
        target_probs: List of lists; target_probs[i][t] is the target policy
                      probability for the action taken at step t of episode i
        behavior_probs: List of lists; behavior_probs[i][t] is the behavior policy
                        probability for the action taken at step t of episode i

    Returns:
        Tuple of (ordinary_is_estimate, weighted_is_estimate), each rounded to 4 decimals
    """
    weight_sum = []
    for i in range(len(target_probs)):
        rho = 1
        for p, q in zip(target_probs[i], behavior_probs[i]):
            rho *= p / q
        weight_sum.append(rho)
    weighted_sum = sum([a * b for a, b in zip(returns, weight_sum)])
    return rou(weighted_sum / len(target_probs)), weighted_sum / sum(weight_sum)
    










