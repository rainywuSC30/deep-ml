import numpy as np

def softmax(scores: list[float]) -> list[float]:
    # Your code here
    scores = np.asarray(scores, dtype=np.float64)
    max_z = np.max(scores)
    res = np.exp(scores - max_z) / np.sum(np.exp(scores - max_z))
    return res.tolist()