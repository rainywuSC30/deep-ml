import numpy as np

def generalized_policy_iteration(
    num_states: int,
    num_actions: int,
    transitions: np.ndarray,
    rewards: np.ndarray,
    discount: float,
    num_iterations: int,
    eval_sweeps: int,
    terminal_states: list
) -> dict:
    """
    Simulate Generalized Policy Iteration on a finite MDP.
    
    Args:
        num_states: Number of states in the MDP
        num_actions: Number of actions available
        transitions: Shape (S, A, S) transition probabilities
        rewards: Shape (S, A, S) reward function
        discount: Discount factor gamma in [0, 1]
        num_iterations: Number of GPI cycles (eval + improve)
        eval_sweeps: Number of synchronous policy evaluation sweeps per cycle
        terminal_states: List of terminal state indices
    
    Returns:
        Dictionary with:
            'values': List of floats (rounded to 4 decimal places)
            'policy': List of ints (action for each state)
    """
    V = np.zeros(num_states)
    policy = np.zeros(num_states, dtype=int)
    for _ in range(num_iterations):
        for _ in range(eval_sweeps):
            Q = np.sum(transitions * (rewards + discount * V), axis=-1)
            V = Q[np.arange(num_states), policy]
        Q = np.sum(transitions * (rewards + discount * V), axis=-1)
        policy = np.argmax(Q, axis=-1)
    return {
        'values': np.round(V, 4).tolist(),
        'policy': policy.tolist()
    }


