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
    Vs, rho = [], []
    for episode in episodes:
        G = []
        mp = {}
        for i, (s, a, r) in enumerate(episode):
            G.append(r)
            if s not in mp:
                mp[s] = i 
        g = 0
        for t in range(len(G) - 1, -1, -1):
            G[t] += gamma * g 
            g = G[t]
        if state in mp:
            Vs.append(G[mp[state]])  
        else: 
            continue
        ins = 1
        for i in range(len(episode) - 1, -1, -1):
            s, a, r = episode[i]
            if i < mp[state]:
                break
            ins *= target_policy[(s, a)] / behavior_policy[(s, a)] if (s, a) in target_policy else 0
        rho.append(ins)
    if len(Vs) == 0: 
        return 0, 0
    ordinary_IS = sum([p * g for p, g in zip(rho, Vs)]) / len(Vs)
    if sum(rho) == 0:
        weighted_IS = 0
    else:
        weighted_IS = sum([p * g for p, g in zip(rho, Vs)]) / sum(rho)
    return round(ordinary_IS, 4), round(weighted_IS, 4)