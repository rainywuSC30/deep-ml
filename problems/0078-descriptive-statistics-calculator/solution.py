import numpy as np

def descriptive_statistics(data: list | np.ndarray) -> dict:
    """
    Calculate various descriptive statistics metrics for a given dataset.
    
    Args:
        data: List or numpy array of numerical values
    
    Returns:
        Dictionary containing mean, median, mode, variance, standard deviation,
        percentiles (25th, 50th, 75th), and interquartile range (IQR)
    """
    res = {}
    res['mean'] = np.mean(data)
    res['median'] = np.median(data)
    vals, counts = np.unique(data, return_counts=True)
    res['mode'] = vals[np.argmax(counts)]
    res['variance'] = np.mean((data - res['mean'])**2)
    res['standard_deviation'] = np.sqrt(res['variance'])
    res['25th_percentile'] = np.percentile(data, q=25)
    res['50th_percentile'] = np.percentile(data, q=50)
    res['75th_percentile'] = np.percentile(data, q=75)
    q1, q3 = np.percentile(data, q=[25, 75])
    res['interquartile_range'] = q3 - q1
    return res


