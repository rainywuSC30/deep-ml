import numpy as np

def off_policy_mc_prediction(episodes, target_policy, behavior_policy, gamma, state):
    """
    Estimate state value using off-policy Monte Carlo with importance sampling.
    
    Args:
        episodes: list of episodes, each episode is a list of (state, action, reward) tuples
        target_policy: dict mapping (state, action) -> probability under target policy
        behavior_policy: dict mapping (state, action) -> probability under behavior policy
        gamma: discount factor (float)
        state: the state to evaluate
    
    Returns:
        Tuple of (ordinary_is_estimate, weighted_is_estimate), both rounded to 4 decimals
    """
    weighted_sum, weight_sum = 0, 0
    n = 0
    for episode in episodes:
        start = next(
            (i for i, (s, _, _) in enumerate(episode) if s == state),
            None
        )
        if start is None:
            continue
        G, rho = 0, 1
        for t in range(len(episode) - 1, start - 1, -1):
            s, a, r = episode[t]
            G = r + gamma * G 
            rho *= target_policy.get((s, a), 0) / behavior_policy[(s, a)]
        weight_sum += rho 
        weighted_sum += rho *  G 
        n += 1
    ordinary_IS = weighted_sum / n if n else 0
    weighted_IS = weighted_sum / weight_sum if weight_sum  else 0
    return round(ordinary_IS, 4), round(weighted_IS, 4)











