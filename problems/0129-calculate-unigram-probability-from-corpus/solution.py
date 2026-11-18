def unigram_probability(corpus: str, word: str) -> float:
    tokens = corpus.split()
    if not tokens: return 0
    return round(tokens.count(word) / len(tokens),4)