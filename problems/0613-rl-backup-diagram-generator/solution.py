def rl_backup_diagram(
    transitions: dict,
    policy: list,
    state: int,
    backup_type: str,
    V: list,
    gamma: float
) -> dict:
    """
    Generate a structured backup diagram for RL value estimation.
    
    Args:
        transitions: Dict mapping (state, action) -> list of (prob, next_state, reward)
        policy: 2D list where policy[s][a] = probability of action a in state s
        state: The state to compute the backup for
        backup_type: 'v_expectation' or 'v_optimal'
        V: List of current state value estimates
        gamma: Discount factor
    
    Returns:
        Dictionary with keys: action_values, aggregation, backed_up_value, diagram
    """
    actions_values = {}
    backed_up_value = 0
    diagram = []
    for (s, a), trans in transitions.items():
        if s != state: continue
        vals = 0
        for p, ns, r in trans:
            vals += p * (r + gamma * V[ns])
        actions_values[a] = vals
    if backup_type == 'v_expectation':
        for a, v in actions_values.items():
            backed_up_value += v * policy[state][a]
    elif backup_type == 'v_optimal':
        backed_up_value = max(actions_values.values())

    for a in sorted(actions_values.keys()):
        res = {}
        res['actions'] = a
        res['policy_prob'] = policy[state][a]
        res['transitions'] = []
        for p, ns, r in transitions[(state, a)]:
            d = {}
            d['next_state'] = ns
            d['prob'] = p
            d['reward'] = r 
            d['target'] = r + gamma * V[ns]
            d['contribution'] = p * d['target']
            res['transitions'].append(d)
        diagram.append(res)

    return {
        'action_values': actions_values,
        'aggregation': "expectation" if backup_type == 'v_expectation' else "maximization",
        "backed_up_value": backed_up_value,
        'diagram': diagram
    }



    