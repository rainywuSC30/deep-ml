from collections import Counter


def byte_pair_encoding(corpus: dict, num_merges: int) -> list:
    merges = []

    for _ in range(num_merges):
        counts = Counter()
        for text, freq in corpus.items():
            tokens = text.split()
            for pair in zip(tokens, tokens[1:]):
                counts[pair] += freq

        best = max(counts, key=counts.get, default=None)
        if best is None:
            break

        a, b = best
        merges.append(best)

        new_corpus = Counter()
        for text, freq in corpus.items():
            tokens = text.split()
            merged = []
            i = 0

            while i < len(tokens):
                if i + 1 < len(tokens) and tokens[i] == a and tokens[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(tokens[i])
                    i += 1

            new_corpus[" ".join(merged)] += freq

        corpus = new_corpus

    return merges