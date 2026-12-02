import numpy as np

def lda_predict(X_train, y_train, X_test):
    """
    Fit a binary LDA classifier on (X_train, y_train) and predict labels for X_test.

    Args:
        X_train: array-like of shape (n_samples, n_features)
        y_train: array-like of shape (n_samples,) with values in {0, 1}
        X_test:  array-like of shape (n_test, n_features)

    Returns:
        List[int] of predicted labels (0 or 1) for each row in X_test.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    n, d = X_train.shape
    X_1 = X_train[y_train == 1]
    X_0 = X_train[y_train == 0]
    mu0 = np.mean(X_0, axis=0)
    mu1 = np.mean(X_1, axis=0)
    sw = (X_1 - mu1).T @ (X_1 - mu1) + (X_0 - mu0).T @ (X_0 - mu0)
    w = np.linalg.inv(sw) @ (mu1 - mu0)
    c = w @ (mu0 + mu1) / 2
    score = X_test @ w
    y_pred = np.where(score > c, 1, 0)
    return y_pred.tolist()