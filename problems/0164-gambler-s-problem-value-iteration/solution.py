import numpy as np
def gambler_value_iteration(ph, theta=1e-9):
    """
    Computes the optimal value function and policy for the Gambler's Problem.
    Args:
      ph: probability of heads
      theta: convergence threshold
    Returns:
      V: list of values for all states 0..100
      policy: list of optimal stakes for all states 0..100
    """
    V = np.zeros(101)
    policy = np.zeros(101, dtype=int)
    states = np.arange(1, 100)[:, None]
    actions = np.arange(1, 51)[None, :]
    valid = actions <= np.minimum(states, 100 - states)
    win = np.clip(states + actions, 0, 100)
    lose = np.clip(states - actions, 0, 100)
    reward = (win == 100).astype(float)
    while True:
      delta = 0.0
      for s in range(1, 100):
        old_v = V[s]
        i = s - 1
        Q = ph * (reward[i] + V[win[i]]) + (1 - ph) * V[lose[i]]
        Q[~valid[i]] = -np.inf
        V[s] = np.max(Q)
        delta = max(delta, np.abs(V[s] - old_v))
      if delta < theta:
        break
    Q = ph * (reward + V[win]) + (1 - ph) * V[lose]
    Q[~valid] = -np.inf 
    policy[1:100] = np.argmax(Q, axis=1) + 1
    return V.tolist(), policy.tolist()

    