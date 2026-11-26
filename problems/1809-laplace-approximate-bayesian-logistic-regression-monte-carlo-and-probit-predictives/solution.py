import numpy as np


def _sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def laplace_logreg(X, y, prior_var, n_iter=50):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    n_features = X.shape[1]
    w = np.zeros(n_features)
    identity = np.eye(n_features)
    prior_precision = identity / prior_var

    def curvature(w):
        mu = _sigmoid(X @ w)
        s = mu * (1.0 - mu)
        H = X.T @ (s[:, None] * X) + prior_precision
        return mu, H

    for _ in range(n_iter):
        mu, H = curvature(w)
        gradient = X.T @ (mu - y) + w / prior_var
        step = np.linalg.solve(H, gradient)
        w -= step

        if np.linalg.norm(step) < 1e-12:
            break

    # 用最终的 MAP 权重重新计算 Hessian
    _, H = curvature(w)
    Sigma = np.linalg.solve(H, identity)
    return w, Sigma


def predictive(X_test, w_map, Sigma, method, n_samples=1000, seed=0):
    X_test = np.asarray(X_test, dtype=float)
    w_map = np.asarray(w_map, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)

    if method == "plugin":
        return _sigmoid(X_test @ w_map)

    if method == "mc":
        rng = np.random.default_rng(seed)
        L = np.linalg.cholesky(Sigma)
        z = rng.standard_normal((n_samples, w_map.size))
        sampled_weights = w_map + z @ L.T
        logits = X_test @ sampled_weights.T
        return _sigmoid(logits).mean(axis=1)

    if method == "probit":
        m = X_test @ w_map
        v = np.sum((X_test @ Sigma) * X_test, axis=1)
        return _sigmoid(m / np.sqrt(1.0 + np.pi * v / 8.0))

    raise ValueError("method must be 'plugin', 'mc', or 'probit'")