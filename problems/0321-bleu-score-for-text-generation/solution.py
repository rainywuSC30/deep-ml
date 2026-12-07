import numpy as np
from collections import Counter

def get_bp(x, arr):
    if x == 0: return 0
    min_l = np.inf
    r = None
    for l in arr:
        if abs(x - l) < min_l:
            min_l = abs(x - l)
            r = l
    if x >= r: return  1
    return np.exp(1 - r / x)
    

def bleu_score(candidate: list[str], references: list[list[str]], max_n: int = 4) -> float:
    """
    Calculate BLEU score for a candidate sentence against reference sentences.
    
    Args:
        candidate: List of tokens in the candidate sentence
        references: List of reference sentences, each as a list of tokens
        max_n: Maximum n-gram order (default: 4)
    
    Returns:
        BLEU score between 0 and 1
    """
    if len(candidate) == 0: return 0
    bp = get_bp(len(candidate), [len(s) for s in references])
    bleu = 1
    for n_gram in range(1, max_n + 1):
        cntc = Counter()
        cntr = [Counter() for _ in range(len(references))]
        for i in range(len(candidate) - n_gram + 1):
            cntc[tuple(candidate[i: i+n_gram])] += 1
        for i, seq in enumerate(references):
            for j in range(len(seq) - n_gram + 1):
                cntr[i][tuple(seq[j:j+n_gram])] += 1
        n_match = 0
        for k, gv in cntc.items():
            n_match += min(gv, max([cntr[i][k] for i in range(len(references))]))
        p_ngram = n_match / (len(candidate) - n_gram + 1)
        bleu *= p_ngram
    return bp * bleu ** (1 / max_n)

            