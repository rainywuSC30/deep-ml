import numpy as np

def simulate_mdp(P, R, policy, start_state, terminal_states, gamma, num_episodes, max_steps, seed=42):
    """
    Simulate episodes in an MDP and compute discounted returns.
    
    Args:
        P: Transition probabilities, shape (n_states, n_actions, n_states)
        R: Rewards, shape (n_states, n_actions, n_states)
        policy: Stochastic policy, shape (n_states, n_actions)
        start_state: Initial state for each episode
        terminal_states: List of terminal state indices
        gamma: Discount factor
        num_episodes: Number of episodes to simulate
        max_steps: Maximum steps per episode
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (episode_returns, average_return)
    """
    np.random.seed(seed)
    n_states, n_actions = policy.shape
    terminates = set(terminal_states)
    episode_returns = []
    for i in range(num_episodes):
        s = start_state
        tot_returns, discount = 0, 1
        for step in range(max_steps):
            a = np.random.choice(n_actions, p=policy[s])
            ns = np.random.choice(n_states, p=P[s, a])
            r = R[s, a, ns] * discount
            discount *= gamma
            tot_returns += r
            if ns in terminates:
                break
            s = ns
        episode_returns.append(tot_returns)
    average_return = round(np.mean(episode_returns), 4)
    return [round(x, 4) for x in episode_returns], average_return 


    