import numpy as np

def impute_missing_data(data: np.ndarray, strategy: str = 'mean') -> np.ndarray:
    """
    Impute missing values in a 2D array using the specified strategy.
    
    Args:
        data: 2D numpy array with missing values represented as np.nan
        strategy: Imputation strategy - 'mean', 'median', or 'mode'
        
    Returns:
        2D numpy array with missing values imputed
    """
    res = np.array(data, dtype=np.float32, copy=True)
    n_features = data.shape[1]
    for i in range(n_features):
        cols = res[:, i]
        is_miss = np.isnan(cols)
        missing = cols[is_miss]
        observed = cols[~is_miss]
        if strategy == 'mean':
            fill_vals = np.mean(observed)
        elif strategy == 'median':
            fill_vals = np.median(observed)
        elif strategy == 'mode':
            vals, counts = np.unique(observed, return_counts=True)
            fill_vals = vals[np.argmax(counts)]
        cols[is_miss] = fill_vals
    return res
        