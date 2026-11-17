import numpy as np

def accuracy_score(y_true, y_pred):
    acc = np.sum(y_true == y_pred) / y_true.shape[0]
    return acc 