import numpy as np

def epsilon_soft_mc_control(
    episodes: list,
    n_states: int,
    n_actions: int,
    gamma: float = 0.9,
    epsilon: float = 0.1
) -> tuple:
    """
    Epsilon-soft on-policy Monte Carlo control.
    
    Args:
        episodes: List of episodes, each is a list of (state, action, reward) tuples
        n_states: Number of states
        n_actions: Number of actions
        gamma: Discount factor
        epsilon: Epsilon for epsilon-soft policy
    
    Returns:
        Tuple of (Q, policy) as 2D lists rounded to 4 decimal places
    """
    def get_policy(Q):
        a_best = np.argmax(Q, axis=-1)
        p = np.zeros_like(Q)
        p += epsilon / n_actions
        p += (1 - epsilon) * np.eye(n_actions)[a_best]
        return p 
    Q = np.zeros((n_states, n_actions))
    cnt = np.zeros((n_states, n_actions))
    for episode in episodes:
        G = []
        mp = {}
        for i, (s, a, r) in enumerate(episode):
            G.append(r)
            if (s, a) not in mp:
                mp[(s, a)] = i 
                cnt[s, a] += 1
        g = 0
        for i in range(len(G) - 1, -1, -1):
            G[i] += gamma * g 
            g = G[i]
        for (s, a), idx in mp.items():
            Q[s, a] += (G[mp[s, a]] - Q[s, a]) / cnt[s, a]
        policy = get_policy(Q)
    return Q, policy
        



