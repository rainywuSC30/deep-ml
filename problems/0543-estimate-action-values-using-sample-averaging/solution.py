def sample_average_action_values(k: int, actions: list, rewards: list) -> tuple:
    """
    Estimate action values using sample averaging.
    
    Args:
        k: Number of possible actions (labeled 0 to k-1)
        actions: List of actions taken at each time step
        rewards: List of rewards received at each time step
        
    Returns:
        Tuple of (Q, N) where Q is estimated values and N is selection counts
    """
    q = [0] * k
    n = [0] * k
    for a, r in zip(actions, rewards):
        n[a] += 1
        q[a] += (r - q[a]) / n[a]
    return q, n