import numpy as np


def kmeans_partial(X_chunk, centroids):
    # TODO: nearest-centroid labels; per-cluster coordinate sums (k, d) and int64 counts (k,)
    k, d = centroids.shape
    sums = np.zeros((k, d), dtype=float)
    counts = np.zeros(k, dtype=np.int64)
    distance = np.sum((X_chunk[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    x_to_c = np.argmin(distance, axis=1)
    np.add.at(sums, x_to_c, X_chunk)
    counts = np.bincount(x_to_c, minlength=k).astype(np.int64)
    return sums, counts

def parallel_kmeans(X, centroids, n_chunks, n_iters):
    # TODO: per iteration: array_split, map kmeans_partial, reduce sums/counts, new centroids (empty clusters keep the old one)
    k, d = centroids.shape
    for _ in range(n_iters):
        chunks = np.array_split(X, n_chunks)
        total_sums = np.zeros((k, d), dtype=float)
        total_counts = np.zeros(k, dtype=np.int64)
        for chunk in chunks:
            sums, counts = kmeans_partial(chunk, centroids)
            total_sums += sums 
            total_counts += counts
        non_empty = total_counts > 0
        centroids[non_empty] = (total_sums[non_empty] / total_counts[non_empty, None])
    return centroids
        
