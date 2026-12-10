import numpy as np


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def sgns_loss_and_grads(W_in, W_out, center, context, negatives):
    vc = W_in[center]          # (d,)
    uo = W_out[context]        # (d,)
    uk = W_out[negatives]      # (K, d)

    pos_score = uo @ vc       # 标量
    neg_scores = uk @ vc      # (K,)

    # -log(sigmoid(pos_score)) - sum(log(sigmoid(-neg_scores)))
    loss = (
        np.logaddexp(0.0, -pos_score)
        + np.logaddexp(0.0, neg_scores).sum()
    )

    pos_coeff = sigmoid(pos_score) - 1.0
    neg_coeff = sigmoid(neg_scores)

    grad_v_c = pos_coeff * uo + neg_coeff @ uk
    grad_u_o = pos_coeff * vc
    grad_u_negs = neg_coeff[:, None] * vc

    return loss, grad_v_c, grad_u_o, grad_u_negs


def sgd_update(W_in, W_out, center, context, negatives, lr):
    loss, grad_v_c, grad_u_o, grad_u_negs = sgns_loss_and_grads(
        W_in, W_out, center, context, negatives
    )

    W_in[center] -= lr * grad_v_c
    W_out[context] -= lr * grad_u_o
    np.add.at(W_out, negatives, -lr * grad_u_negs)

    return loss