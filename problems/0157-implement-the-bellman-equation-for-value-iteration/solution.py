import numpy as np

def bellman_update(V, transitions, gamma):
    """
    Perform one step of value iteration using the Bellman equation.
    Args:
      V: np.ndarray, state values, shape (n_states,)
      transitions: list of dicts. transitions[s][a] is a list of (prob, next_state, reward, done)
      gamma: float, discount factor
    Returns:
      np.ndarray, updated state values
    """
    n_states = len(V)
    V_new = np.zeros(n_states)
    for s, d in enumerate(transitions):
      maxv = 0
      for a, trans in d.items():
        val = 0
        for p, ns, r, done in trans:
          val += p * (r + gamma * (V[ns] if not done else 0))
        maxv = max(maxv, val)
        V_new[s] = maxv
    return V_new
