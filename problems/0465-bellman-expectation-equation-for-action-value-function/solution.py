import numpy as np

def bellman_q_value(states: list, actions: list, transition_probs: dict, rewards: dict, policy: dict, gamma: float, theta: float = 1e-6) -> dict:
    """
    Compute Q^pi(s, a) for all state-action pairs using iterative policy evaluation
    based on the Bellman expectation equation for action-values.

    Args:
        states: List of state identifiers
        actions: List of action identifiers
        transition_probs: Dict mapping (s, a, s') -> P(s'|s,a)
        rewards: Dict mapping (s, a, s') -> R(s,a,s')
        policy: Dict mapping (s, a) -> pi(a|s)
        gamma: Discount factor
        theta: Convergence threshold

    Returns:
        Dict mapping (s, a) -> Q-value rounded to 4 decimal places
    """
    Q = {(s, a): 0.0 for s in states for a in actions}
    delta = np.inf
    while(delta >= theta):
        V = {s: sum(policy.get((s, a), 0.0) * Q[(s, a)] for a in actions) for s in states}
        Q_new = {}
        delta = 0.0
        for s in states:
            for a in actions:
                Q_new[(s, a)] = sum([
                    transition_probs.get((s, a, ns), 0.0) * 
                    (rewards.get((s, a, ns), 0.0) + gamma * V[ns]) 
                    for ns in states
                ])
                delta = max(delta, Q_new[(s, a)] - Q[(s, a)])
        Q = Q_new
    return {key: round(val, 4) for key, val in Q.items()}


