import numpy as np


def dot_product_scores(Z, pairs):
    indices_u = [u for u,_ in pairs]
    indices_v = [v for _, v in pairs]
    return np.sum(Z[indices_u] * Z[indices_v], axis=1)


def sample_negative_pairs(edge_set, n, num, rng):
    # TODO: rng.integers(0, n, size=2) until num valid, distinct, non-edge pairs are found
    i = 0
    res = []
    vis = set()
    while i < num:
        u, v = sorted(rng.integers(0, n, size=2))
        if u == v or  (u, v) in vis or (u, v) in edge_set: continue
        i += 1
        res.append((u, v))
        vis.add((u, v))
    return sorted(res)


def link_bce_loss(pos_scores, neg_scores):
    # TODO: mean(-log sigmoid(pos)) + mean(-log sigmoid(-neg))
    pos_scores = np.asarray(pos_scores, dtype=np.float64)
    neg_scores = np.asarray(neg_scores, dtype=np.float64)
    return float(np.mean(np.logaddexp(0, -pos_scores)) + np.mean(np.logaddexp(0, neg_scores)))

def link_auc(pos_scores, neg_scores):
    # TODO: fraction of (pos, neg) pairs with pos > neg, ties count 0.5
    pos_scores = np.asarray(pos_scores, dtype=np.float64)
    neg_scores = np.asarray(neg_scores, dtype=np.float64)
    scores =  np.select(
        [pos_scores[:, None] > neg_scores[None, :],
        pos_scores[:, None] == neg_scores[None, :]],
        [1, 0.5],
        default=0
    )
    return np.mean(scores)

def hits_at_k(pos_scores, neg_scores, k):
    # TODO: rank = 1 + number of negatives strictly above; fraction with rank <= k
    pos_scores = np.asarray(pos_scores, dtype=np.float64)
    neg_scores = np.asarray(neg_scores, dtype=np.float64)
    mask = pos_scores[:, None] < neg_scores[None, :]
    topk = np.sum(mask, axis=1) < k 
    return np.mean(topk)

def mean_reciprocal_rank(pos_scores, neg_scores):
    pos_scores = np.asarray(pos_scores, dtype=np.float64)
    neg_scores = np.asarray(neg_scores, dtype=np.float64)
    mask = pos_scores[:, None] < neg_scores[None, :]
    rank = 1 + np.sum(mask, axis=1)
    return np.mean(1 / rank)
