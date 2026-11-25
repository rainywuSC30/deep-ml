import numpy as np

def entropy(y):
    n = y.shape[0]
    _, counts = np.unique(y, return_counts=True)
    p_k = counts / n
    H = -np.sum(p_k * np.log2(p_k))
    return H

def entropy_split_selection(X: np.ndarray, y: np.ndarray) -> tuple:
    """
    Find the best feature and threshold for splitting based on information gain.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Labels of shape (n_samples,)
    
    Returns:
        Tuple of (best_feature_index, best_threshold, best_info_gain)
    """
    n_samples, n_features = X.shape
    best_feature_index, best_threshold, best_info_gain = 0, 0, -np.inf
    H_s = entropy(y)
    for i in range(n_features):
        vals = np.unique(X[:, i])
        split_vals = [(vals[i - 1] + vals[i]) / 2 for i in range(1, len(vals))]
        for v in split_vals:
            mask = X[:, i] <= v
            sleft = np.count_nonzero(mask)
            sright = n_samples - sleft
            H_left = entropy(y[mask])
            H_right = entropy(y[~mask])
            info_gain = H_s - (sleft / n_samples * H_left + sright / n_samples * H_right)
            if info_gain > best_info_gain:
                best_info_gain = info_gain
                best_threshold = v
                best_feature_index = i
    return best_feature_index, best_threshold, max(0, best_info_gain)