import numpy as np


def cosine_step(alpha0, t, total_steps, eps=0.1):
    """Step size for update t (0-based) out of total_steps: alpha0 at t = 0, decaying towards eps * alpha0."""
    alpha = alpha0 * (eps + (1 - eps) * 0.5 * (1 + np.cos(np.pi * t / total_steps)))
    return alpha

def e_means(X, init_centroids, batch_size, epochs, alpha0, eps=0.1, finalize=True, perms=None):
    """Mini-batch k-means with EMA counts and sums. Return the (k, d) centroids."""
    """
    最后一轮收到过点的簇：用上述均值覆盖。
    最后一轮没有收到点的簇：保留 EMA 质心。
    finalize=False：所有簇直接返回 EMA 质心。 
    """
    k, d = init_centroids.shape 
    n = X.shape[0]
    N = np.full(k, 1e-10, dtype=float)
    S = N[:, None] * init_centroids
    last_sums = np.zeros((k, d), dtype=float)
    last_counts = np.zeros(k, dtype=np.int64)
    batches_per_epoch = (n + batch_size - 1) // batch_size
    total_steps = epochs * batches_per_epoch
    t = 0
    for epoch in range(epochs):
        if perms is None:
            order = np.arange(n)
        else:
            order = np.asarray(perms[epoch], dtype=np.intp)
        
        for start in range(0, n, batch_size):
            batch_indices = order[start: start + batch_size]
            X_batch = X[batch_indices]
            
            C = S / N[:, None]
            distance = np.sum((X_batch[:, None, :] - C[None, :, :]) ** 2, axis=2)
            labels = np.argmin(distance, axis=1)
            batch_sums = np.zeros((k, d), dtype=float)
            np.add.at(batch_sums, labels, X_batch)
            batch_counts = np.bincount(labels, minlength=k)
            
            if finalize and epoch == epochs - 1:
                last_sums += batch_sums
                last_counts += batch_counts
            alpha = cosine_step(alpha0, t, total_steps, eps)
            gamma = 1 - alpha
            N = gamma * N + alpha * batch_counts
            S = gamma * S + alpha * batch_sums
            t += 1
    C = S / N[:, None]
    # 最后一轮修正：
    if finalize:
        non_empty = last_counts > 0
        C[non_empty] = (last_sums[non_empty] / last_counts[non_empty, None])
    return C 
