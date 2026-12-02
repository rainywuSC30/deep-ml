import numpy as np

def cross_val_predict(X, y, k):
    """
    Return out-of-fold predictions for every sample using k-fold
    cross-validation with a linear regression model (with intercept).
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    a, b = divmod(n, k)
    indices = np.arange(n)
    y_oof = np.zeros(n)
    for i in range(k):
        test_mask = np.zeros(n, dtype=bool)
        st = a * i + min(i, b)
        length = a + (i < b)
        test_mask[indices[st: st+length]] = True
        X_train, X_test = X[~test_mask], X[test_mask]
        D_train = np.column_stack((np.ones((len(X_train), 1)), X_train))
        D_test = np.column_stack((np.ones((len(X_test), 1)), X_test))
        y_train, y_test = y[~test_mask], y[test_mask]
        w, _, _, _ = np.linalg.lstsq(D_train, y_train, rcond=None)
        y_oof[test_mask] = D_test @ w
    return y_oof 