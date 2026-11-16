import numpy as np

def segment_image(image, k: int, max_iters: int = 100):
    """
    Segment an RGB image using K-Means clustering on pixel colors.

    Args:
        image: nested list / array of shape (H, W, 3) with pixel values.
        k: number of clusters.
        max_iters: maximum number of K-Means iterations.

    Returns:
        Segmented image as a nested list of shape (H, W, 3).
    """
    image = np.asarray(image, dtype=float)
    h, w, _ = image.shape
    X = image.reshape(-1, image.shape[2])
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
    distance = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
    x_to_c = np.argmin(distance, axis=1)
    res = C[x_to_c]
    return res.reshape(h, w, -1).tolist()