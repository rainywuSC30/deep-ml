import numpy as np

def poincare_dist(u, v):
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return np.arccosh(1 + 2 * np.sum((u - v)**2) / ((1 - np.sum(u**2)) * (1 - np.sum(v**2))))

def poincare_dist_grad(u, v):
    alpha = 1 - np.sum(u**2)
    beta = 1 - np.sum(v**2)
    gamma = 1 + 2 * np.sum((u - v)**2) / (alpha * beta)
    return 4 / (beta * np.sqrt(gamma**2 - 1)) * (((np.sum(v**2)-2*u@v + 1) / (alpha**2)) * u - v / alpha)

def poincare_loss(Z, pos_pairs, neg_lists):
    res = []
    for k in range(len(pos_pairs)):
        d = []
        zu = Z[pos_pairs[k][0]]
        zv = Z[pos_pairs[k][1]]
        d.append(np.exp(-poincare_dist(zu, zv)))
        for v in neg_lists[k]:
            d.append(np.exp(-poincare_dist(zu, Z[v])))
        d = np.asarray(d, dtype=np.float64)
        res.append(-np.log(d[0] / np.sum(d)))
    return np.mean(np.asarray(res, dtype=np.float64))
        

def riemannian_sgd_step(Z, egrad, lr, eps=1e-5):
    radius = 1 - eps
    res = Z - lr * (1 - np.sum(Z**2, axis=-1, keepdims=True))**2 / 4 * egrad
    norms = np.linalg.norm(res, axis=1, keepdims=True)
    return res / np.maximum(1.0, norms / radius)
