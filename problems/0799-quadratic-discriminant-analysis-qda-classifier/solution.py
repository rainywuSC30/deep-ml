import numpy as np


def qda_predict(X_train, y_train, X_test):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)
    X_test = np.asarray(X_test, dtype=np.float64)

    n = X_train.shape[0]
    classes, counts = np.unique(y_train, return_counts=True)
    scores = np.empty((X_test.shape[0], classes.size))

    for j, (k, n_k) in enumerate(zip(classes, counts)):
        X_k = X_train[y_train == k]
        mu_k = X_k.mean(axis=0)
        centered = X_k - mu_k
        cov_k = centered.T @ centered / n_k

        _, log_det = np.linalg.slogdet(cov_k)
        
        diff = X_test - mu_k
        
        solved = np.linalg.solve(cov_k, diff.T).T
        mahalanobis_sq = np.sum(diff * solved, axis=1)
        scores[:, j] = (
            -0.5 * log_det
            - 0.5 * mahalanobis_sq
            + np.log(n_k / n)
        )

    return classes[np.argmax(scores, axis=1)].tolist()