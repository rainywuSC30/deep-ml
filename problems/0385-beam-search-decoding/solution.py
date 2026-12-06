import numpy as np

def beam_search_decode(log_probs: np.ndarray, beam_width: int, top_k: int = 1) -> list:
    """
    Perform beam search decoding over a sequence of log-probability distributions.
    
    Args:
        log_probs: numpy array of shape (T, V) with log-probabilities at each step
        beam_width: number of beams to maintain at each step
        top_k: number of top sequences to return
    
    Returns:
        List of (sequence, score) tuples sorted by score descending
    """
    res = [([], 0)]
    for step in log_probs:
        candidate = []
        for seq, score in res:
            for token, v in enumerate(step):
                new_seq = seq + [token]
                new_score = score + v
                candidate.append((new_seq, new_score))
        candidate.sort(key=lambda x: x[1], reverse=True)
        res = candidate[:top_k]
    return res
            