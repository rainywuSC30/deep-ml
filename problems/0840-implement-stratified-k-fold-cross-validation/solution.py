import numpy as np

def stratified_kfold_indices(y, n_splits):
    """
    Generate train/test indices for stratified K-fold cross-validation.

    Args:
        y: 1D array-like of integer class labels
        n_splits: number of folds

    Returns:
        A list of [train_indices, test_indices] pairs, one per fold.
    """
    n = len(y)
    indices = np.arange(n)
    res = []  
    for i in range(n_splits):
        test_mask = np.zeros(n, dtype=bool)
        for val in np.unique(y):
            idxs = indices[y == val]
            sz = len(idxs)
            a, b = divmod(sz, n_splits)
            st = a * i + min(i, b) 
            length = a + (i < b)
            test_mask[idxs[st : st+length]] = True
        res.append([indices[~test_mask], indices[test_mask]])
    return res