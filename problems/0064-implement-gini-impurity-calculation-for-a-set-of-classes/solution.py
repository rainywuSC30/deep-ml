
import numpy as np

def gini_impurity(y):
    """
    Calculate Gini Impurity for a list of class labels.

    :param y: List of class labels
    :return: Gini Impurity rounded to three decimal places
    """
    y = np.asarray(y, dtype=np.int32)
    _, cnts = np.unique(y, return_counts=True)
    P = cnts / y.shape[0]
    gini = 1 - np.sum(P**2)

    return np.round(gini, 3)