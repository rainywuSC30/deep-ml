import numpy as np
def k_means_clustering(points: list[tuple[float, ...]], 
                       k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    X = np.asarray(points, dtype=float) # (n, d)
    C = np.asarray(initial_centroids, dtype=float) # (k, d)
    if C.shape[0] != k:
        raise ValueError("中心个数必须为 k 个")
    for _ in range(max_iterations):
        eud = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        labels = np.argmin(eud, axis=1)
        new_C = C.copy()
        for i in range(k):
            cluster_points = X[labels == i]
            if cluster_points.shape[0] > 0:
                new_C[i] = np.mean(cluster_points, axis=0)
        
        if np.array_equal(new_C, C):
            break;
        C = new_C
    return [tuple(row) for row in np.round(C, 4).tolist()]