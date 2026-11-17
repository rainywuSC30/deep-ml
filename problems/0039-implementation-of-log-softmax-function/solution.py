import numpy as np

def log_softmax(scores: np.ndarray) -> np.ndarray:
    max_x = np.max(scores)
    lg_softmax = scores - max_x - np.log(np.sum(np.exp(scores-max_x)))
    return lg_softmax