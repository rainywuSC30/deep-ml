import numpy as np

def gae_encode(A, X, W1, W2):
    A_tilde = A + np.eye(A.shape[0])
    D_tilde = np.diag(np.sum(A_tilde, axis=1))
    scale = np.divide(
        1,
        np.sqrt(D_tilde),
        out=np.zeros_like(D_tilde),
        where=D_tilde > 0
    )
    A_hat = scale @ A_tilde @ scale
    return A_hat @ np.maximum(0, A_hat @ X @ W1) @ W2

def gae_logits(Z, pairs):
    indices_i = [i for i,_ in pairs]
    indices_j = [j for _,j in pairs]
    Z_i, Z_j = Z[indices_i], Z[indices_j]
    return np.sum(Z_i* Z_j, axis=1)

def gae_loss(A, Z, pos_weight=None):
    N = A.shape[0]
    logits = Z@Z.T
    if pos_weight is None:
        pos_weight = (N**2 - np.sum(A)) / np.sum(A)
    loss = np.maximum(0, logits) - logits * A  + np.log(1 + np.exp(-np.abs(logits)))
    weights = np.where(A > 0, pos_weight, 1.0)
    return np.mean(loss * weights)

def sampled_gae_loss(Z, pos_pairs, neg_pairs):
    pos_logits = gae_logits(Z, pos_pairs)
    neg_logits = gae_logits(Z, neg_pairs)
    pos_loss = np.logaddexp(0, -pos_logits)
    neg_loss = np.logaddexp(0, neg_logits)
    return( np.sum(pos_loss) + np.sum(neg_loss)) / (len(pos_pairs) + len(neg_pairs))

def vgae_sample(mu, logvar, eps):
    return mu + np.exp(0.5 * logvar) * eps

def vgae_kl(mu, logvar):
    loss = mu**2 + np.exp(logvar) - logvar - 1
    return np.mean(np.sum(0.5 * loss, axis=-1))
