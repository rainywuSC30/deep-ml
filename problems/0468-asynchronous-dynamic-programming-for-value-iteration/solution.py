import numpy as np

def async_value_iteration(num_states: int, transitions: list, gamma: float, update_order: list) -> list:
    """
    Perform asynchronous value iteration on an MDP.
    
    Args:
        num_states: Number of states in the MDP
        transitions: transitions[s][a] = [(prob, next_state, reward), ...]
        gamma: Discount factor
        update_order: Sequence of state indices to update (in order)
    
    Returns:
        List of float values representing the value function
    """
    V = np.zeros(num_states)
    for s in update_order:
        maxv = 0
        for trans in transitions[s]:
            val = 0
            for p, ns, r in trans:
                val += p * (r + gamma * V[ns])
            maxv = max(maxv, val)
        V[s] = maxv
    return V