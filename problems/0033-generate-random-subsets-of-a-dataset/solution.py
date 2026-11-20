import numpy as np

def get_random_subsets(X, y, n_subsets, replacements=True):
    n = X.shape[0] 
    subset_size = n if replacements else n // 2
    res = []
    for _ in range(n_subsets):
        sub = np.random.choice(n, subset_size, replace=replacements)
        res.append((X[sub, :], y[sub]))
    return res