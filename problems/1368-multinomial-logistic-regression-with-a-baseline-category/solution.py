import numpy as np


def multinomial_probs(x: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Class probabilities under a baseline-category multinomial logistic model.

    Args:
        x (np.ndarray): (p,) feature vector, without an intercept term.
        B (np.ndarray): (K-1, p+1) coefficients for classes 1..K-1, intercept first.

    Returns:
        np.ndarray: (K,) probabilities, class 0 first, summing to 1.
    """
    p = x.shape 
    d = np.concatenate(([1], x))
    eta = np.concatenate([[0], B @ d])
    eta = eta - eta.max()
    return np.exp(eta) / np.sum(np.exp(eta))
