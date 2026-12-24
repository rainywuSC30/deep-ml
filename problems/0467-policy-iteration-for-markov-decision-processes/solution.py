import numpy as np

def policy_iteration(num_states: int, num_actions: int, transitions: list, gamma: float, theta: float = 1e-8) -> tuple:
    """
    Implement the Policy Iteration algorithm for solving MDPs.
    
    Args:
        num_states: Number of states in the MDP
        num_actions: Number of actions available in each state
        transitions: transitions[s][a] = [(prob, next_state, reward), ...]
        gamma: Discount factor
        theta: Convergence threshold for policy evaluation
    
    Returns:
        Tuple of (policy, values) where policy is a list of ints
        and values is a list of floats rounded to 4 decimal places
    """
    max_outcomes = max(
        len(transitions[i][j])
        for i in range(num_states)
        for j in range(num_actions)
    )
    P = np.zeros((num_states, num_actions, max_outcomes))
    S_next = np.zeros((num_states, num_actions, max_outcomes), dtype=int)
    R = np.zeros((num_states, num_actions, max_outcomes))
    for s in range(num_states):
        for a in range(num_actions):
            for k, (p, ns, r) in enumerate(transitions[s][a]):
                P[s, a, k] = p
                S_next[s, a, k] = ns 
                R[s, a, k] = r 
    V = np.zeros(num_states)
    policy = np.zeros(num_states, dtype=np.int32)
    
    while True:
        delta = np.inf 
        while delta >= theta:
            Q = np.sum(P * (R + gamma * V[S_next]), axis=2)
            V_new = Q[np.arange(num_states), policy]
            delta = np.max(np.abs(V_new - V))
            V = V_new
        Q = np.sum(P * (R + gamma * V[S_next]), axis=2)
        new_policy = np.argmax(Q, axis=1)
        if np.array_equal(policy, new_policy):
            break 
        policy = new_policy
    return policy.tolist(), np.round(V, 4).tolist()






