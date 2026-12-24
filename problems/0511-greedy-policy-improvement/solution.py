def greedy_policy_improvement(V: dict, transitions: dict, gamma: float) -> tuple:
    """
    Perform greedy policy improvement given a value function and MDP model.
    
    Args:
        V: dict mapping state -> float (state-value function)
        transitions: dict mapping (state, action) -> list of (probability, next_state, reward)
        gamma: float, discount factor
    
    Returns:
        tuple: (policy, Q)
            policy: dict mapping state -> best action
            Q: dict mapping (state, action) -> float
    """
    Q = {}
    policy = {}
    for (s, a), outcomes in transitions.items():
        for p, ns, r in outcomes:
            Q.setdefault((s, a), 0)
            Q[(s, a)] += p * (r + gamma * V[ns])
        if (
            s not in policy 
            or Q[(s, a)] > Q[(s, policy[s])]
            or (Q[(s, a)] == Q[(s, policy[s])] and a < policy[s])
        ):
            policy[s] = a 
    return policy, Q

    