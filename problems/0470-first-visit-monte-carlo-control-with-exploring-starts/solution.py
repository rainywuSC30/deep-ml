import numpy as np

def mc_control_exploring_starts(env: dict, n_states: int, n_actions: int, gamma: float, n_episodes: int, max_steps: int = 100, seed: int = 42) -> tuple:
    """
    First-visit Monte Carlo control with exploring starts.
    
    Args:
        env: dict mapping (state, action) -> (next_state, reward, done)
        n_states: number of states
        n_actions: number of actions
        gamma: discount factor
        n_episodes: number of episodes to run
        max_steps: max steps per episode
        seed: random seed for reproducibility
    
    Returns:
        Q: np.ndarray of shape (n_states, n_actions) with action-value estimates
        policy: np.ndarray of shape (n_states,) with greedy policy
    """
    np.random.seed(seed)
    Q = np.zeros((n_states, n_actions))
    cnt = np.zeros((n_states, n_actions))
    policy = np.random.randint(n_actions, size=n_states)
    for _ in range(n_episodes):
        s = np.random.randint(n_states)
        a = np.random.randint(n_actions)
        G = []
        mp = {}
        for i in range(max_steps):
            if (s, a) not in env: break
            ns, r, done = env[(s, a)]
            G.append(r)
            if (s, a) not in mp: 
                mp[(s, a)] = i
                cnt[s, a] += 1
            if done: break
            s = ns
            a = policy[s]
        g = 0
        for i in range(len(G) - 1, -1, -1):
            G[i] += gamma * g 
            g = G[i]
        for (s, a), idx in mp.items():
            Q[s, a] += (G[idx] - Q[s, a]) / cnt[s][a]
        policy = np.argmax(Q, axis=-1)
    return Q, policy
