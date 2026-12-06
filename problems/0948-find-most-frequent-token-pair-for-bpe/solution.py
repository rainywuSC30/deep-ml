from collections import Counter
def most_frequent_pair(sequences):
    """
    Args:
        sequences: list[list[int]] - list of token ID sequences
    Returns:
        tuple(int, int) or None - the most frequent adjacent pair, with ties
        broken by first appearance. Returns None if no pair exists.
    """
    cnt = Counter(s for seq in sequences for s in zip(seq, seq[1:]))
    return max(cnt, key=cnt.get, default=None)