import numpy as np


def simulate_clt(
    distribution: str, n: int, runs: int = 10000, seed: int = 42
) -> dict:
    np.random.seed(seed)
    size = (runs, n)

    if distribution == "uniform":
        samples = np.random.uniform(0, 1, size=size)
        mu, variance = 0.5, 1 / 12
    elif distribution == "exponential":
        samples = np.random.exponential(scale=1.0, size=size)
        mu, variance = 1.0, 1.0
    elif distribution == "bernoulli":
        p = 0.3
        samples = np.random.uniform(0, 1, size=size) < p
        mu, variance = p, p * (1 - p)
    else:
        raise ValueError(f"Unsupported distribution: {distribution}")

    sample_means = samples.mean(axis=1)
    z = (sample_means - mu) / np.sqrt(variance / n)
    return {"mean": float(z.mean()), "std": float(z.std())}