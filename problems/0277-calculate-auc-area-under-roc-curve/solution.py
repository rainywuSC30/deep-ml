import numpy as np

def calculate_auc(y_true, y_scores):
    """
    Calculate the Area Under the ROC Curve (AUC).
    
    Args:
        y_true: List or array of binary ground truth labels (0 or 1)
        y_scores: List or array of predicted probabilities or confidence scores
        
    Returns:
        AUC value as a float
    """
    n = len(y_true)
    y_true = np.asarray(y_true, dtype=np.float32)
    y_scores = np.asarray(y_scores, dtype=np.float32)
    tpr = [0.0]
    fpr = [0.0]
    P = np.sum(y_true)
    N = n - P
    auc = 0
    for score in np.unique(y_scores)[::-1]:
        mask = y_scores >= score
        TP = np.sum(y_true[mask])
        FP = np.count_nonzero(mask & (y_true == 0))
        tpr_i, fpr_i = TP / P, FP / N
        auc += (tpr[-1] + tpr_i) / 2 * (fpr_i - fpr[-1])
        tpr.append(tpr_i)
        fpr.append(fpr_i)
    return auc
        