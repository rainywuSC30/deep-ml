import numpy as np

def compute_confusion_matrix(y_true, y_pred, num_classes, normalize=None, round_decimals=4):
    """
    Compute a KxK confusion matrix with optional normalization.

    Args:
        y_true: Iterable of true labels in [0, K-1]
        y_pred: Iterable of predicted labels in [0, K-1]
        num_classes: K, number of classes
        normalize: None | 'true' | 'pred' | 'all'
        round_decimals: decimals to round when normalization is applied

    Returns:
        list[list[int|float]] confusion matrix
    """
    diag = np.eye(num_classes, dtype=int)
    y_true = diag[y_true]
    y_pred = diag[y_pred]
    confusion_matrix = y_true.T @ y_pred
    if normalize is None:
        return confusion_matrix
    if normalize == 'true':
        totals = np.sum(confusion_matrix, axis=1, keepdims=True)
    elif normalize == 'pred':
        totals = np.sum(confusion_matrix, axis=0)
    elif normalize == 'all': 
        totals = np.sum(confusion_matrix)
    res = np.divide(confusion_matrix, totals, out=np.zeros_like(confusion_matrix, dtype=np.float32),
                    where=totals > 0)
    return np.round(res, round_decimals).tolist()
    