import numpy as np

def compute_roc_curve(y_true: list, y_scores: list) -> tuple:
    """
    Compute ROC curve points (FPR, TPR) for binary classification.
    
    Args:
        y_true: Binary ground truth labels (0 or 1)
        y_scores: Predicted scores/probabilities for the positive class
    
    Returns:
        Tuple of (fpr, tpr) where each is a list of floats
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_scores = np.asarray(y_scores, dtype=np.float32)
    n = y_true.shape[0]
    indices = np.argsort(y_scores)[::-1]
    y_scores = y_scores[indices]
    y_true = y_true[indices]
    P = np.sum(y_true)
    N = n - P
    tpr = [0.0]
    fpr = [0.0]
    for score in np.unique(y_scores)[::-1]:
        mask = y_scores >= score
        TP = np.sum(y_true[mask])
        FP = np.count_nonzero(mask & (y_true == 0))
        tpr.append(TP / P)
        fpr.append(FP / N)
    return fpr, tpr