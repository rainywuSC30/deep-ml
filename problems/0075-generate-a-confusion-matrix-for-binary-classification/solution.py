
from collections import Counter
import numpy as np

def confusion_matrix(data):
    y = np.asarray(data, dtype=np.int64)
    yt = y[:, 0]
    yp = y[:, 1]
    TP = np.sum((yt == yp) & (yp == 1))
    FP = np.sum((yt == 0) & (yp == 1))
    TN = np.sum((yt == yp) & (yp == 0))
    FN = np.sum((yp == 0) & (yt == 1))
    res = [[TP, FN], [FP, TN]]
    return res
