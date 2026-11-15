import numpy as np

def elbow_wcss(X: np.ndarray, k_values: list, max_iters: int = 100) -> list:
    """
    Compute WCSS (inertia) for each k in k_values using K-Means.

    Args:
        X: Data of shape (n_samples, n_features)
        k_values: List of cluster counts to evaluate
        max_iters: Maximum number of Lloyd iterations

    Returns:
        List of WCSS values (rounded to 4 decimals), one per k
    """
    wcss = []
    for k in k_values:
        C = X[:k, :].copy()
        for _ in range(max_iters):
            distance = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
            new_C = C.copy()
            x_to_c = np.argmin(distance, axis=1)
            for i in range(k):
                cluster_points = X[x_to_c == i, :]
                if cluster_points.shape[0] == 0:
                    continue
                new_C[i] = np.mean(cluster_points, axis=0)
            if np.array_equal(C, new_C):
                break
            C = new_C
        final_distance = np.sum((X[:, None, :] - C[None, :, :])**2, axis=2)
        v = np.min(final_distance, axis=1).sum()
        wcss.append(v)
    return wcss
        