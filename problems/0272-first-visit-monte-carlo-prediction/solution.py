import numpy as np
from collections import defaultdict

def first_visit_mc_prediction(
    episodes: list[list[tuple[int, float]]],
    n_states: int,
    gamma: float
) -> np.ndarray:
    """
    Estimate state values using First-Visit Monte Carlo prediction.
    
    Args:
        episodes: List of episodes. Each episode is a list of (state, reward) tuples.
                 The reward at index i is the reward received AFTER leaving state i.
        n_states: Number of states (states are integers 0 to n_states-1)
        gamma: Discount factor
        
    Returns:
        V: Estimated state values as numpy array of shape (n_states,)
    """
    V = np.zeros(n_states)
    first_visit_mc_prediction = defaultdict(list)
    for episode in episodes:
        vis = set()
        mp = {}
        G = []
        for i, (s, r) in enumerate(episode):
            G.append(r)
            if s not in vis:
                vis.add(s)
                mp[s] = i
        g = 0
        for i in range(len(G)-1, -1, -1):
            G[i] = G[i] + gamma * g
            g = G[i]
        for k, idx in mp.items():
            first_visit_mc_prediction[k].append(G[idx])
    for s, returns in first_visit_mc_prediction.items():
        sm = 0
        for rtn in returns:
            sm += rtn
        V[s] = sm / len(returns)
    return V
            


