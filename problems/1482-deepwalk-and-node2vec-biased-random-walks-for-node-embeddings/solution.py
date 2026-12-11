import numpy as np


def random_walk(adj, start, length, rng):
    # TODO: uniform walk via rng.choice(adj[cur]); stop early at a dead end
    walks = [start]
    for _ in range(length - 1):
        nodes = adj[start]
        if len(nodes) == 0:
            return walks
        start = rng.choice(nodes)
        walks.append(start)
    return walks


def node2vec_probs(adj, prev, cur, p, q):
    # TODO: weights 1/p (back to prev), 1 (neighbour of prev), 1/q (otherwise), normalized
    res = []
    for x in adj[cur]:
        if x == prev:
            res.append(1 / p)
        elif x in adj[prev]:
            res.append(1)
        else: res.append(1 / q)
    res = np.asarray(res, dtype=np.float64)
    return res / np.sum(res)


def node2vec_walk(adj, start, length, p, q, rng):
    walks = [start]
    pre = start
    start = rng.choice(adj[start])
    for _ in range(length - 1):
        walks.append(start)
        if len(adj[start]) == 0:
            break
        nxt = rng.choice(adj[start], p=node2vec_probs(adj, pre, start, p, q))
        pre = start
        start = nxt
    return walks


def generate_walks(adj, num_walks, length, rng, p=1.0, q=1.0):
    res = []
    for _ in range(num_walks):
        for start in range(len(adj)):
            res.append(node2vec_walk(adj, start, length, p, q, rng))
    return res
    

def skipgram_pairs(walks, window):
    res = []
    for walk in walks:
        for i, v in enumerate(walk):
            for j in range(max(0, i - window), min(len(walk), i + window + 1)):
                if i == j: continue
                res.append((v, walk[j]))
    return res
