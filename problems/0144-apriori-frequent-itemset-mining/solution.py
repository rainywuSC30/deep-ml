import itertools
from collections import defaultdict

def apriori(transactions, min_support=0.5, max_length=None):
    """
    Returns: dict mapping frozenset(itemset) -> support (float)
    """
    if len(transactions) == 0 or not 0 <= min_support <= 1:
        raise ValueError
    n_tran = len(transactions)
    items = set()
    for t in transactions:
        items.update(t)
    n_item = len(items)
    res = defaultdict(float)
    candidates = {frozenset(s) for s in itertools.combinations(items, 1)}
    max_len = min(max_length, n_item) if max_length else n_item
    for size in range(1, max_len + 1):
        freq = set()
        for cand in candidates:
            counts = sum([frozenset(cand) <= t for t in transactions])
            p = counts / n_tran
            if p >= min_support:
                freq.add(cand)
                res[cand] = p
        if not freq or size == max_len:
            break 
            
        candidates = set()
        for a, b in itertools.combinations(freq, 2):
            merged = a | b
            if len(merged) == size + 1 and all(frozenset(s) in freq 
                                               for s in itertools.combinations(merged, size)):
                candidates.add(merged)
        if not candidates:
            break
    return res if len(res) > 0 else {}