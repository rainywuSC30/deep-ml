def rl_backup(backup_type: str, transitions, gamma: float, values: dict, policy: dict = None) -> float:
    """
    Compute the result of an RL backup operation.

    Args:
        backup_type: One of 'action_value', 'state_value', 'optimal_value'
        transitions: For 'action_value': list of (prob, next_state, reward).
                     For 'state_value'/'optimal_value': dict {action: [(prob, next_state, reward), ...]}.
        gamma: Discount factor
        values: Dict mapping state -> current value estimate
        policy: Dict mapping action -> probability (only for 'state_value')

    Returns:
        Backed-up value rounded to 4 decimal places
    """
    if backup_type == 'action_value':
        val = 0
        for p, ns, r in transitions:
            val += p * (r + gamma * values[ns])
        return val
    elif backup_type == 'state_value':
        val = 0
        for a, pa in policy.items():
            for p, ns, r in transitions[a]:
                val += pa * (p * (r + gamma * values[ns]))
        return val
    elif backup_type == 'optimal_value':
        maxv = 0
        for a, trans in transitions.items():
            val = 0
            for p, ns, r in trans:
                val += p * (r + gamma * values[ns])
            maxv = max(maxv, val)
        return maxv


