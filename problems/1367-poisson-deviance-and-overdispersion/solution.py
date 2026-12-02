import numpy as np


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Poisson deviance, using the convention 0 * log(0) = 0."""
    deviance = np.where(y > 0, y * np.log(y / mu) - (y - mu), mu)
    return float(2 * sum(deviance))


def dispersion_ratio(y: np.ndarray, mu: np.ndarray, n_params: int) -> float:
    """Pearson chi-square divided by (n - n_params)."""
    n = y.shape[0]
    dispersion = 1 / (n - n_params) * np.sum((y - mu)**2 / mu)
    return float(dispersion)
