import numpy as np

def precision_recall_curve(y_true: list, y_scores: list) -> tuple:
    """
    Compute precision-recall pairs for different probability thresholds.
    
    Args:
        y_true: List of true binary labels (0 or 1)
        y_scores: List of predicted probabilities or confidence scores
    
    Returns:
        Tuple of (precisions, recalls, thresholds) where each is a list
    """
    n = y_true
    y_true = np.asarray(y_true, dtype=np.int16)
    y_scores = np.asarray(y_scores, dtype=np.float32)
    P = np.sum(y_true)
    precisions, recalls, thresholds = [], [], []
    for score in np.unique(y_scores)[::-1]:
        mask = y_scores >= score
        TP = np.count_nonzero(mask & (y_true == 1))
        FP = np.count_nonzero(mask & (y_true == 0))
        precisions.append(TP / (TP + FP) if TP > 0 else 0)
        recalls.append(TP / P if TP > 0 else 0)
        thresholds.append(score)
    return precisions, recalls, thresholds