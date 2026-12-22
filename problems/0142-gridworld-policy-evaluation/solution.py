def gridworld_policy_evaluation(policy: dict, gamma: float, threshold: float) -> list[list[float]]:
    """
    Evaluate state-value function for a policy on a 5x5 gridworld.
    
    Args:
        policy: dict mapping (row, col) to action probability dicts
        gamma: discount factor
        threshold: convergence threshold
    Returns:
        5x5 list of floats
    """
    actions = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}
    V = [[0] * 5 for _ in range(5)]
    terminal_points = set(
        [(0, 4), (0, 0), (4, 0), (4, 4)]
    )
    delta = float('inf')
    while delta >= threshold:
        V_new = [[0.0] * 5 for _ in range(5)]
        delta = 0
        for i in range(5):
            for j in range(5):
                if (i, j) in terminal_points:
                    continue
                for k, (dx, dy) in actions.items():
                    p = policy[(i, j)][k]
                    ni, nj = i + dx, j + dy
                    if not (0 <= ni < 5 and 0 <= nj < 5):
                        ni, nj = i, j
                    V_new[i][j] += p * (-1 + gamma * V[ni][nj])
                delta = max(delta, abs(V_new[i][j] - V[i][j]))
        V = V_new
    return V 
