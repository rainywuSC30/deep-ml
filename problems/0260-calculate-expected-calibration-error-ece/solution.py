import numpy as np

def expected_calibration_error(y_true, y_prob, n_bins=10):
    """
    Calculate the Expected Calibration Error (ECE).
    
    Args:
        y_true: List or array of true binary labels (0 or 1)
        y_prob: List or array of predicted probabilities for the positive class
        n_bins: Number of bins for grouping predictions (default: 10)
    
    Returns:
        float: ECE value rounded to 3 decimal places
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n = y_true.shape[0]
    edges = np.linspace(0, 1, num=n_bins+1)
    bin_ids = np.digitize(y_prob, edges[1: -1], right=True) # 这样从 0开始，如果edges,则从[1-b_bins]
    res = 0
    for i in range(n_bins):
        mask = bin_ids == i
        if not any(mask):
            continue
        m = np.sum(mask)
        acc = y_true[mask].sum() / m
        conf = np.mean(y_prob[mask])
        res += m / n * abs(acc - conf)
    return np.round(res, 3)