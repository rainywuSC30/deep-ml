from collections import Counter
def calculate_f1_score(y_true, y_pred):
    """
    Calculate the F1 score based on true and predicted labels.

    Args:
        y_true (list): True labels (ground truth).
        y_pred (list): Predicted labels.

    Returns:
        float: The F1 score rounded to three decimal places.
    """
    counts = Counter(zip(y_true, y_pred))
    TP = counts[(1, 1)]
    FP = counts[(0, 1)]
    FN = counts[(1, 0)]
    denominator = 2 * TP + FP + FN 
    if denominator == 0:
        return 0.0
    return round(2 * TP / denominator, 3)
    