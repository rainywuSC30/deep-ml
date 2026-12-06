import numpy as np


def length_penalty(length, alpha):
    """
    The paper's length penalty ((5 + length) / 6) ** alpha.
    """
    return ((5 + length) / 6)**alpha


def beam_search(log_probs, beam_size, alpha, eos_id):
    res = [([], 0.0)]
    finished = []

    def rank_key(hypothesis):
        seq, raw_score = hypothesis
        score = raw_score / length_penalty(len(seq), alpha)
        return -score, seq

    for step in log_probs:
        candidates = []
        for seq, raw_score in res:
            for token, log_prob in enumerate(step):
                candidates.append((seq + [token], raw_score + float(log_prob)))

        candidates.sort(key=rank_key)

        res = []
        for seq, raw_score in candidates[:beam_size]:
            if seq[-1] == eos_id:
                finished.append((seq, raw_score))
            else:
                res.append((seq, raw_score))

        if not res:
            break

    seq, raw_score = min(finished + res, key=rank_key)
    score = raw_score / length_penalty(len(seq), alpha)
    return seq, round(score, 4)