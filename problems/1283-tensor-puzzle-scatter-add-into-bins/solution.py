import numpy as np

def scatter_add(values: np.ndarray, indices: np.ndarray, n_bins: int) -> np.ndarray:
    """Sum values into bins given by indices."""
    bins = np.arange(n_bins)[:, None]
    mask = bins == indices[None, :]
    return np.sum(mask * values[None, :], axis=1)
