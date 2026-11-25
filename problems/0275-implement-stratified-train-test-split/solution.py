import numpy as np

def stratified_train_test_split(X, y, test_size, random_seed=None):
    """
    Split data into train and test sets while maintaining class proportions.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Label vector of shape (n_samples,)
        test_size: Proportion of data for test set (0 < test_size < 1)
        random_seed: Random seed for reproducibility
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    np.random.seed(random_seed)
    train_indices, test_indices = [], []
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        np.random.shuffle(indices)
        n_test = int(len(indices) * test_size)
        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])
    test_indices = np.asarray(test_indices, dtype=np.int32)
    train_indices = np.asarray(train_indices, dtype=np.int32)
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]