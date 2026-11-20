import numpy as np
from typing import List, Tuple

def k_fold_cross_validation(n_samples: int, k: int = 5, shuffle: bool = True) -> List[Tuple[List[int], List[int]]]:
    """
    Generate train/test index splits for k-fold cross-validation.
    
    Args:
        n_samples: Total number of samples in the dataset
        k: Number of folds (default 5)
        shuffle: Whether to shuffle indices before splitting (default True)
    
    Returns:
        List of (train_indices, test_indices) tuples
    """
    indices = np.arange(n_samples)
    if shuffle: np.random.shuffle(indices)
    sz, m = divmod(n_samples, k)
    start = 0
    res = []
    for i in range(k):
        end = start + sz + (i < m)
        test = indices[start: end]
        train = np.concatenate((indices[:start], indices[end:]))
        res.append((train.tolist(), test.tolist()))
        start = end
    return res