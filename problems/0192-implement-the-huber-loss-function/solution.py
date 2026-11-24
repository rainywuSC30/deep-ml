import numpy as np
def huber_loss(y_true, y_pred, delta=1.0):
    """
    Compute the Huber Loss between true and predicted values.

    Args:
        y_true (float | list[float]): Ground truth values
        y_pred (float | list[float]): Predicted values
        delta (float): Transition threshold between MSE and MAE behavior

    Returns:
        float: Average Huber loss
    """
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    mask = np.abs(y_true - y_pred) <= delta
    loss = np.mean(np.where(mask, 0.5 * (y_pred - y_true)**2, 
                           delta * (np.abs(y_true - y_pred) - 0.5 * delta)))
    return loss    