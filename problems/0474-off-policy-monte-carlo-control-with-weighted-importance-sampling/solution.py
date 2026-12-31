import numpy as np

def off_policy_mc_control(episodes: list, behavior_policy: dict, n_states: int, n_actions: int, gamma: float = 1.0) -> list:
    """
    Off-policy Monte Carlo control using weighted importance sampling.
    
    Args:
        episodes: List of episodes. Each episode is a list of (state, action, reward) tuples.
        behavior_policy: Dict mapping (state, action) -> probability under behavior policy.
        n_states: Number of states.
        n_actions: Number of actions.
        gamma: Discount factor.
    
    Returns:
        Q-values as a nested list of shape (n_states, n_actions), rounded to 4 decimal places.
    """
    Q = np.zeros((n_states, n_actions))
    C = np.zeros((n_states, n_actions))
    for episode in episodes:
        g, w = 0, 1
        for s, a, r in episode[::-1]:
            g = r + gamma * g 
            C[s, a] += w
            Q[s, a] += w / C[s, a] *(g - Q[s, a])
            if np.argmax(Q[s]) != a:
                break
            w *= 1 / behavior_policy[(s, a)]
    return Q.tolist()
