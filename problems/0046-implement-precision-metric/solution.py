import numpy as np
def precision(y_true, y_pred):
    TP = (y_true == 1) & (y_pred == 1)
    P = y_pred == 1
    return np.sum(TP) / np.sum(P) if np.sum(P) > 0 else 0
