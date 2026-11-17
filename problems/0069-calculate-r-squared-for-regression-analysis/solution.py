
import numpy as np

def r_squared(y_true, y_pred):
    y_mean = np.mean(y_true)
    SST = np.sum((y_true - y_mean)**2)
    SSR = np.sum((y_true - y_pred)**2)
    return np.round(1 - SSR / SST, 3)
