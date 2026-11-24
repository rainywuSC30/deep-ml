import numpy as np

def focal_loss(y_true, y_pred, gamma=2.0, alpha=None):
    """
    Compute Focal Loss for multi-class classification.
    
    Args:
        y_true: Ground truth labels as class indices (list or 1D array)
        y_pred: Predicted probabilities (2D array, shape: [n_samples, n_classes])
        gamma: Focusing parameter (default: 2.0)
        alpha: Class weights (optional, list or 1D array of length n_classes)
    
    Returns:
        float: Average focal loss
    """
    y_pred = np.asarray(y_pred, dtype=np.float32)
    if alpha is None:
        alpha = np.ones(y_pred.shape[1])
    alpha = np.asarray(alpha, dtype=np.float32)
    p_t = y_pred[np.arange(y_pred.shape[0]), y_true]
    focal_weight = (1 - p_t) ** gamma
    ce = -np.log(p_t)
    return np.mean(alpha[y_true] * focal_weight * ce)