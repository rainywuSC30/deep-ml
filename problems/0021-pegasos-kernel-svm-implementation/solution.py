import numpy as np

def kernel_linear(x, y, sigma=None):
    return x @ y

def kernel_rbf(x, y, sigma):
    return np.exp(-np.sum((x - y)**2)/(2*sigma**2))
    

def pegasos_kernel_svm(data: np.ndarray, labels: np.ndarray, kernel='linear', lambda_val=0.01, iterations=100, sigma=1.0) -> tuple:
    """
    Train a kernel SVM using the deterministic Pegasos algorithm.
    
    Args:
        data: Training data of shape (n_samples, n_features)
        labels: Labels of shape (n_samples,) with values in {-1, 1}
        kernel: 'linear' or 'rbf'
        lambda_val: Regularization parameter
        iterations: Number of training iterations
        sigma: RBF kernel bandwidth (only used if kernel='rbf')
    
    Returns:
        Tuple of (alphas, bias) where alphas is a list and bias is a float
    """
    n_samples, n_features = data.shape
    alpha = np.zeros(n_samples)
    K = kernel_linear if kernel == 'linear' else kernel_rbf
    bias = 0
    for t in range(1, iterations + 1):
        eta = 1 / (lambda_val * t)
        for i, x in enumerate(data):
            g = 0
            for j, y in enumerate(data):
                g += alpha[j] * labels[j] * K(x, y, sigma)
            g += bias
            if labels[i] * g < 1:
                alpha[i] = alpha[i] + eta * (1 - lambda_val * alpha[i])
                bias += eta * labels[i]
            else:
                alpha[i] = alpha[i] - eta * lambda_val * alpha[i]
    return (alpha, bias)
    
    