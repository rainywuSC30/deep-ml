import numpy as np

def davies_bouldin_index(X, labels):
    """
    Calculate the Davies-Bouldin Index for clustering evaluation.
    
    Parameters:
    X: numpy array of shape (n_samples, n_features) - data points
    labels: numpy array of shape (n_samples,) - cluster labels
    
    Returns:
    float: Davies-Bouldin Index rounded to 4 decimal places
    """
    n_samples, n_features = X.shape
    n_clusters = np.max(labels) + 1
    if n_clusters == 1:
        return 0
    cores = np.zeros((n_clusters, n_features))
    scatter = np.zeros(n_clusters)
    M = np.zeros((n_clusters, n_clusters))
    for i in range(n_clusters):
        points = X[labels == i, :]
        cores[i] = np.mean(points, axis=0)
        scatter[i] = np.mean(np.linalg.norm(points - cores[i], axis=1))
    for i in range(n_clusters):
        dis = np.linalg.norm(cores - cores[i], axis=1)
        M[i] = dis
    R = np.zeros((n_clusters, n_clusters))
    DB = 0
    for i in range(n_clusters):
        r = 0
        for j in range(n_clusters):
            if i == j: continue
            R[i, j] = (scatter[i] + scatter[j]) / M[i, j]
            r = max(r, R[i, j])
        DB += r 
    return round(DB / n_clusters, 4)
    
    