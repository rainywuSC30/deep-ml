import numpy as np
def disorder(apples: list) -> float:
    """
    Compute the disorder in a basket of apples.
    """
    # gini impurity
    apples = np.asarray(apples)
    n = apples.shape[0]
    vals, counts = np.unique(apples, return_counts=True)
    return 1 - np.sum((counts / n)**2)