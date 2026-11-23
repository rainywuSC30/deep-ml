# Implement your function below.
from collections import Counter
def rouge_1_score(reference: str, candidate: str) -> dict:
    """
    Compute ROUGE-1 score between reference and candidate texts.
    
    Returns a dictionary with precision, recall, and f1.
    """
    ref = reference.split()
    generate = candidate.split()
    ref_cnt = Counter(ref)
    gen_cnt = Counter(generate)
    n_ref, n_gen = len(ref), len(generate)
    n_match = 0
    for k, v in gen_cnt.items():
        n_match += min(v, ref_cnt[k])
    P = n_match / n_gen
    R = n_match / n_ref
    F1 = 2 * P * R / (P + R) if n_match else 0
    return {
        'precision': P,
        'recall': R,
        'f1': F1
    }