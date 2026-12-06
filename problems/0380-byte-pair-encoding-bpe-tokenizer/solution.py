from collections import Counter
def byte_pair_encoding(corpus: dict, num_merges: int) -> list:
    """
    Train a BPE tokenizer on the given corpus.
    
    Args:
        corpus: Dictionary mapping space-separated token sequences to their frequencies.
                Example: {"l o w </w>": 5, "n e w </w>": 6}
        num_merges: Number of merge operations to perform.
    
    Returns:
        List of tuples, where each tuple contains the two tokens that were merged.
        Example: [('l', 'o'), ('lo', 'w')]
    """
    res = []
    for _ in range(num_merges):
        cnt = Counter()
        best = None
        for corp, v in corpus.items():
            seq = corp.split()
            for i in range(len(seq) - 1):
                cnt[(seq[i], seq[i + 1])] += v
        best = max(cnt, key=cnt.get, default=None)
        if best is None:
            break
        res.append(best)
        
        new_corpus = Counter()
        for corp, v in corpus.items():
            tokens = corp.split()
            tmp = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == best:
                    tmp.append(tokens[i] + tokens[i+1])
                    i += 2
                else:
                    tmp.append(tokens[i])
                    i += 1
            new_corpus[' '.join(tmp)] += v
        corpus = new_corpus
    return res                    