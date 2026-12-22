import numpy as np

def bellman_expectation_value(P, R, policy, gamma):
    """
    Compute the state-value function V^pi for a given policy using
    the Bellman expectation equation.
    
    Args:
        P: Transition probabilities, shape (num_states, num_actions, num_states)
        R: Rewards, shape (num_states, num_actions, num_states)
        policy: Stochastic policy, shape (num_states, num_actions)
        gamma: Discount factor
    
    Returns:
        State-value function as numpy array of shape (num_states,)
    """
    P = np.asarray(P, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    policy = np.asarray(policy, dtype=np.float64)

    n_states, n_actions = policy.shape
    p_pi = np.sum(policy[:, :, None] * P, axis=1)
    r_pi = np.sum(policy[:, :, None] * P * R, axis=(1,2))
    v_pi = np.linalg.solve(np.eye(n_states) - gamma * p_pi, r_pi)
    return v_pi



