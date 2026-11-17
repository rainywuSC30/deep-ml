import numpy as np

def f_score(y_true, y_pred, beta):
    """
    Calculate F-Score for a binary classification task.

    :param y_true: Numpy array of true labels
    :param y_pred: Numpy array of predicted labels
    :param beta: Weight of recall relative to precision (beta > 1 favours recall)
    :return: F-Score rounded to three decimal places
    """
    TP = np.sum((y_true == y_pred) & (y_pred == 1))
    FP = np.sum((y_pred == 1) & (y_true == 0))
    NF = np.sum((y_pred == 0) & (y_true == 1))
    precision = TP / (TP + FP)
    recall = TP / (TP + NF)
    return np.round((1 + beta**2) * (precision * recall) / (beta ** 2 * precision + recall), 3) if (precision > 0 or recall > 0) else 0
