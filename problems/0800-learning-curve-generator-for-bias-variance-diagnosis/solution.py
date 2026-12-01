import numpy as np

def learning_curve(X_train, y_train, X_val, y_val, train_sizes, degree, bias_threshold=0.5, variance_threshold=0.5):
    """
    Generate a learning curve and diagnose bias vs variance.

    Returns a dict with 'train_errors', 'val_errors', and 'diagnosis'.
    """
    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.float32)
    train_errors = []
    val_errors = []
    for n in train_sizes:
        X = X_train[: n]
        X_v = X_val[: n]
        y = y_train[: n]
        y_v = y_val[: n]
        phi = np.vander(X.reshape(-1), N=degree+1, increasing=True)
        phi_v = np.vander(X_v.reshape(-1), N=degree+1, increasing=True)
        w = np.linalg.pinv(phi) @ y 
        y_pred = phi @ w
        y_pred_v = phi_v @ w
        mse_t = np.mean((y_pred - y)**2)
        mse_v = np.mean((y_pred_v - y_val)**2)
        train_errors.append(mse_t)
        val_errors.append(mse_v)
    res = {'train_errors': train_errors, 'val_errors': val_errors}
    if train_errors[-1] > bias_threshold:
        res['diagnosis'] = 'high_bias'
    elif val_errors[-1] - train_errors[-1] > variance_threshold:
        res['diagnosis'] = 'high_variance'
    else:
        res['diagnosis'] = 'good_fit'
    return res
        
        