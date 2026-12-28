import numpy as np
from collections import defaultdict

def mc_q_estimation(episodes: list, n_states: int, n_actions: int, gamma: float, method: str = "first_visit") -> list:
    """
    Estimate action-value function Q(s, a) from episodes using Monte Carlo methods.
    
    Args:
        episodes: List of episodes, each episode is a list of (state, action, reward) tuples.
        n_states: Number of states.
        n_actions: Number of actions.
        gamma: Discount factor.
        method: "first_visit" or "every_visit".
    
    Returns:
        Nested list of shape (n_states, n_actions) with Q-values rounded to 4 decimal places.
    """
    Q = np.zeros((n_states, n_actions))
    cnt = np.zeros((n_states, n_actions), dtype=int)
    for episode in episodes:
        G = []
        mp = defaultdict(list)
        for i, (s, a, r) in enumerate(episode):
            G.append(r)
            if method == 'first_visit':
                if (s, a) in mp: continue
                mp[(s, a)].append(i)
            elif method == 'every_visit':
                mp[(s, a)].append(i)
        g = 0
        for t in range(len(G) - 1, -1, -1):
            G[t] += gamma * g 
            g = G[t]
        for k, indices in mp.items():
            for idx in indices:
                Q[k] += G[idx]
                cnt[k] += 1
    return np.divide(
        Q,
        cnt,
        out=np.zeros_like(Q),
        where=cnt>0
    ).round(4).tolist()