import numpy as np

def gaussian_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Implements Gaussian Naive Bayes classifier.
    
    Args:
        X_train: Training features (shape: N_train x D)
        y_train: Training labels (shape: N_train)
        X_test: Test features (shape: N_test x D)
    
    Returns:
        Predicted class labels for X_test (shape: N_test)
    """
    eps = 1e-9
    n, d = X_train.shape
    classes, counts = np.unique(y_train, return_counts=True)
    n_cat = len(classes)
    p_cat = counts / n 
    mu_d = np.zeros((n_cat, d))
    vars_d = np.zeros((n_cat, d))
    for i, label in enumerate(classes):
        mask = y_train == label
        mu_d[i] = np.mean(X_train[mask], axis=0)
        vars_d[i] = np.var(X_train[mask], axis=0)
    def get_logpdf(X):
        return -0.5 * np.log(2 * np.pi * vars_d[None, :]) - (X[:, None, :] - mu_d[None, :])**2 / (2 * vars_d[None, :] + eps)
    log_post = np.log(p_cat)[None, :] + np.sum(get_logpdf(X_test), axis=-1)
    y_pred = np.argmax(log_post, axis=1)
    return classes[y_pred]