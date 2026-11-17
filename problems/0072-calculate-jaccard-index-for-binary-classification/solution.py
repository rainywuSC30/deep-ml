
import numpy as np

def jaccard_index(y_true, y_pred):
    union = np.sum((y_true == y_pred) & (y_true == 1))
    yt = np.sum(y_true == 1)
    yp = np.sum(y_pred == 1)
    allset = yt + yp - union
    if (allset == 0): return 0.0
    jaccard = union / allset 
    return np.round(jaccard, 3) 
