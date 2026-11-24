import numpy as np

def smooth_labels(y_true, num_classes, epsilon):
    """
    Create smoothed one-hot target vectors.

    Args:
        y_true: Iterable[int] of shape (N,) with values in [0, K-1]
        num_classes: int, total number of classes (K)
        epsilon: float in [0, 1]

    Returns:
        np.ndarray of shape (N, K) with smoothed probabilities.
    """
    if epsilon > 1 or epsilon < 0:
        raise ValueError
    diag = np.eye(num_classes, dtype=np.float32)
    m = diag[y_true]
    m = np.where(m == 1, 1 - epsilon + epsilon / num_classes, epsilon / num_classes)
    return m

def label_smoothing_cross_entropy(logits, y_true, num_classes, epsilon=0.1, round_decimals=None):
    """
    Compute mean cross-entropy between logits and smoothed targets using stable log-softmax.

    Args:
        logits: Array-like of shape (N, K), model output scores.
        y_true: Array-like of shape (N,), integer class indices.
        num_classes: int, number of classes (K).
        epsilon: float in [0, 1].
        round_decimals: int | None, round the loss to this many decimals if given.

    Returns:
        float: Mean cross-entropy loss.
    """
    Z = np.asarray(logits, dtype= np.float32)
    if Z.ndim != 2 or Z.shape[1] != num_classes:
        raise ValueError
    t = smooth_labels(y_true, num_classes, epsilon)
    shifted = Z - np.max(Z,axis=1, keepdims=True)
    loss = -np.sum(t * (shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))), axis=1)
    return np.mean(np.round(loss, round_decimals)) if round_decimals is not None else np.mean(loss)

