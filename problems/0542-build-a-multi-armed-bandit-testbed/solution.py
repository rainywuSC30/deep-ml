import numpy as np

def create_bandit_testbed(k: int, num_pulls: int, seed: int = 42) -> tuple:
    """
    Build a k-armed bandit testbed and simulate pulling each arm.
    
    Args:
        k: Number of arms
        num_pulls: Number of times to pull each arm
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (true_values, sample_means, optimal_arm)
    """
    np.random.seed(seed)
    qa = np.random.randn(k)
    sample_means = []
    for i in range(k):
        R = np.random.randn(num_pulls) + qa[i]
        sample_means.append(np.mean(R))
    return qa.tolist(), sample_means, int(np.argmax(qa))


