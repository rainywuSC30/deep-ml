import numpy as np
def hard_voting_classifier(predictions: list[list[int]]) -> list[int]:
    """
    Implement a hard voting classifier using majority vote.
    
    Args:
        predictions: 2D list where predictions[i][j] is classifier i's prediction for sample j
        
    Returns:
        List of final predictions using majority vote
    """
    predictions = np.asarray(predictions)
    vals = np.unique(predictions)
    counts = np.sum(predictions[:, :, None] == vals, axis=0)
    return vals[np.argmax(counts, axis=1)]

