import numpy as np
from collections import defaultdict

def every_visit_mc_prediction(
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
    every_visit_mc_prediction = defaultdict(list)
    for episode in episodes:
        G = []
        mp = {}
        for i, (s, r) in enumerate(episode):
            G.append(r)
            mp[i] = s
        g = 0
        for i in range(len(G)-1, -1, -1):
            G[i] = G[i] + gamma * g
            g = G[i]
        for idx, s in mp.items():
            every_visit_mc_prediction[s].append(G[idx])
    for s, returns in every_visit_mc_prediction.items():
        sm = 0
        for rtn in returns:
            sm += rtn
        V[s] = sm / len(returns)
    return V
            


