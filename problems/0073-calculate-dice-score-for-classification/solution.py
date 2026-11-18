
import numpy as np

def dice_score(y_true, y_pred):
    TP = np.sum((y_true == y_pred) & (y_true == 1))
    FP = np.sum((y_pred == 1) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))
    dice = 2 * TP / (2 * TP + FP + FN)
    return dice if not np.isnan(dice) else 0.0
