import numpy as np

def best_expected_reward(case_values, case_probs):
    # return (blind, informed)
    case_values = np.asarray(case_values, dtype=np.float64)
    case_probs = np.asarray(case_probs, dtype=np.float64)
    blind = np.max(case_probs @ case_values)
    informed = np.sum(case_probs * np.max(case_values, axis=1))
    return blind, informed

def associative_bandit(contexts, true_values, noise, epsilon, seed=0, associative=True):
    # return (Q, mean_reward, frac_optimal)
    rng = np.random.default_rng(seed)
    true_values = np.asarray(true_values)
    noise = np.asarray(noise)
    T = len(contexts)
    C, k = true_values.shape
    rows = C if associative else 1
    Q = np.zeros((rows, k))
    N = np.zeros((rows, k), dtype=int)
    total_reward = 0
    optimal_count = 0
    for t, c in enumerate(contexts):
        row = c if associative else 0
        u = rng.random()
        if u < epsilon:
            a = int(rng.integers(k))
        else:
            a = int(np.argmax(Q[row]))
        if a == np.argmax(true_values[c]):
            optimal_count += 1
        reward = true_values[c, a] + noise[t, a]
        
        N[row, a] += 1
        Q[row, a] += (reward - Q[row, a]) / N[row, a]
        total_reward += reward
        
    mean_reward = total_reward / T 
    frac_optimal = optimal_count / T 
    return Q, mean_reward, frac_optimal




