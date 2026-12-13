import numpy as np

def corrupt(X, perm):
    return X[perm]

def gcn_encode(A, X, W):
    A_tilde = A + np.eye(A.shape[0])
    D_tilde = np.diag(np.sum(A_tilde,axis=1))
    scale = np.divide(
        1,
        D_tilde**0.5,
        out=np.zeros_like(D_tilde, dtype=np.float64),
        where=D_tilde>0
    )
    A_hat = scale @ A_tilde @ scale
    return np.maximum(0, A_hat @ X @ W)

def readout(Z):
    return np.exp(-np.logaddexp(0, -np.mean(Z, axis=0)))

def discriminator(Z, s, Wb):
    return np.exp(-np.logaddexp(0, -Z @ Wb @ s))

def dgi_loss(Z_pos, Z_neg, s, Wb):
    pos_d = discriminator(Z_pos, s, Wb)
    neg_d = discriminator(Z_neg, s, Wb)
    return -0.5 * np.mean(np.log(pos_d) + np.log(1 - neg_d))
