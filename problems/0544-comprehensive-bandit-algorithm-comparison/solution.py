import numpy as np

def epsilon_greedy(true_values, reward_noise, epsilon, seed):
    T, K = reward_noise.shape
    Q = np.zeros(K)
    N = np.zeros(K)
    total_reward = 0
    num_optimal = 0
    for t in range(T):
        reward_t = true_values + reward_noise[t]
        u = np.random.rand()
        if u < epsilon:
            a = np.random.randint(K)
        else:
            a = np.argmax(Q)
        total_reward += reward_t[a]
        if a == np.argmax(true_values):
            num_optimal += 1
        N[a] += 1
        Q[a] += (reward_t[a] - Q[a]) / N[a]
    return {'avg_reward': round(total_reward / T, 4), 'pct_optimal': round(num_optimal * 100 / T, 2)}

def ucb(true_values, reward_noise, ucb_c, seed):
    T, K = reward_noise.shape
    Q = np.zeros(K)
    N = np.zeros(K)
    total_reward = 0
    num_optimal = 0
    for t in range(T):
        reward_t = true_values + reward_noise[t]
        if t < K:
            a = t 
        else:
            bonus = ucb_c * np.sqrt(np.log(t) / N)
            a = np.argmax(Q + bonus)
        total_reward += reward_t[a]
        if a == np.argmax(true_values):
            num_optimal += 1
        N[a] += 1
        Q[a] += (reward_t[a] - Q[a]) / N[a]
    return {'avg_reward': round(total_reward / T, 4), 'pct_optimal': round(num_optimal * 100 / T, 2)}

def gradient_bandit(true_values, reward_noise, gradient_alpha, seed):
    T, K = reward_noise.shape
    H = np.zeros(K)
    total_reward, num_optimal = 0, 0
    for t in range(T):
        reward_t = true_values + reward_noise[t]
        max_h = np.max(H)
        p = np.exp(H - max_h) / (np.sum(np.exp(H - max_h)))
        a = np.random.choice(K, p=p)
        if a == np.argmax(true_values): 
            num_optimal += 1
        mean_r = total_reward / t if t > 0 else 0.0
        total_reward += reward_t[a]
        H -= gradient_alpha * p * (reward_t[a] - mean_r)
        H[a] += gradient_alpha * (reward_t[a] - mean_r)
    return {'avg_reward': round(total_reward / T, 4), 'pct_optimal': round(num_optimal * 100 / T, 2)}

def compare_bandit_algorithms(
    true_values: list,
    reward_noise: list,
    epsilon: float,
    ucb_c: float,
    gradient_alpha: float,
    seed: int
) -> dict:
    """
    Run epsilon-greedy, UCB, and gradient bandit on the same problem instance.

    Args:
        true_values: True action values for each arm, length k.
        reward_noise: Noise table of shape (steps, k).
        epsilon: Exploration rate for epsilon-greedy.
        ucb_c: Confidence parameter for UCB.
        gradient_alpha: Step-size for gradient bandit.
        seed: Random seed for action selection.

    Returns:
        Dictionary with keys 'epsilon_greedy', 'ucb', 'gradient',
        each containing 'avg_reward' and 'pct_optimal'.
    """
    np.random.seed(seed)
    true_values = np.asarray(true_values, dtype=np.float64)
    reward_noise = np.asarray(reward_noise, dtype=np.float64)
    return {
        'epsilon_greedy': epsilon_greedy(true_values, reward_noise, epsilon, seed),
        'ucb': ucb(true_values, reward_noise, ucb_c, seed),
        'gradient': gradient_bandit(true_values, reward_noise, gradient_alpha, seed)
    }
    

