import numpy as np


def transe_distance(E, R, triples):
    # TODO: ||E[h] + R[r] - E[t]||_2 per triple
    heads, relations, tails = np.asarray(triples, dtype=np.int32).T
    H, R, T = E[heads], R[relations], E[tails]
    return np.linalg.norm(H + R - T, axis=1)

def corrupt_triples(triples, replacements, mode):
    res = triples.copy()
    for i in range(len(triples)):
        if mode == 'head':
            res[i][0] = replacements[i]
        if mode == 'tail':
            res[i][2] = replacements[i]
    return res


def margin_loss(d_pos, d_neg, margin):
    # TODO: mean of max(0, margin + d_pos - d_neg)
    d_pos = np.asarray(d_pos, dtype=np.float64)
    d_neg = np.asarray(d_neg, dtype=np.float64)
    return np.mean(np.maximum(0, d_pos - d_neg + margin))

def transe_step(E, R, pos, neg, margin, lr):
    # TODO: gradient step on the margin loss over active triples, then unit-normalize entity rows
    pos = np.asarray(pos, dtype=np.int32)
    neg = np.asarray(neg, dtype=np.int32)
    ph, pr, pt = pos.T
    nh, nr, nt = neg.T
    pos_v = E[ph] + R[pr] - E[pt]
    neg_v = E[nh] + R[nr] - E[nt]
    pos_dist = transe_distance(E, R, pos)
    neg_dist = transe_distance(E, R, neg)
    # 损失
    hinge = margin + pos_dist - neg_dist
    loss_before = np.mean(np.maximum(0, hinge))
    # 需要更新的样本
    active = hinge > 0
    pos_grad = np.divide(
        pos_v,
        pos_dist[:, None],
        out = np.zeros_like(pos_v, dtype=np.float64),
        where=pos_dist[:, None] > 0
    )
    neg_grad = np.divide(
        neg_v,
        neg_dist[:, None],
        out=np.zeros_like(neg_v, dtype=np.float64),
        where=neg_dist[:, None] > 0
    )
    pos_grad *= active[:, None]
    neg_grad *= active[:, None]
    # 梯度累加
    grad_E = np.zeros_like(E, dtype=np.float64)
    grad_R = np.zeros_like(R, dtype=np.float64)
    np.add.at(grad_E, ph, pos_grad)
    np.add.at(grad_R, pr, pos_grad)
    np.add.at(grad_E, pt, -pos_grad)
    np.add.at(grad_E, nh, -neg_grad)
    np.add.at(grad_R, nr, -neg_grad)
    np.add.at(grad_E, nt, neg_grad)
    # 梯度更新
    E_new = E - grad_E * lr
    norm = np.linalg.norm(E_new, axis=1, keepdims=True)
    E_new = np.divide(
        E_new,
        norm,
        out=np.zeros_like(E_new),
        where=norm > 0
    )
    R_new = R - grad_R * lr
    return E_new, R_new, loss_before

def rank_tail(E, R, h, r, t):
    # TODO: 1 + number of entities strictly closer than the true tail
    dis = np.linalg.norm((E[h] + R[r])[None, :] - E, axis=1)
    return int(np.sum(dis < dis[t]) + 1)


