import numpy as np

def soft_voting_classifier(probabilities: np.ndarray, weights: list = None) -> list:
    """
    Implement soft voting for ensemble classification.
    
    Args:
        probabilities: 3D array of shape (n_classifiers, n_samples, n_classes)
        weights: Optional list of weights for each classifier
    
    Returns:
        List of predicted class labels for each sample
    """
    n_classfiers, n_samples, n_classes = probabilities.shape 
    if weights is None:
        weights = [1 / n_classfiers] * n_classfiers
    else:
        weights = weights / np.sum(weights)
    weights = np.asarray(weights, dtype=np.float32)
    probabilities = probabilities.swapaxes(0, 1)
    weighted = np.sum(probabilities * weights[None, :, None], axis=1)
    res = np.argmax(weighted, axis=1)
    return res