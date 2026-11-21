import numpy as np

def calc_gradient(X, y, w, k):
    return 2 / k * X.T @(X @ w - y)

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    m, n = X.shape 
    w = weights
    batch_sizes = {
        'batch': m,
        'stochastic': 1,
        'mini_batch': batch_size
    }
    for _ in range(n_epochs):
        k = batch_sizes[method]
        for start in range(0, m, k):
            end = start + k
            g = calc_gradient(X[start:end], y[start:end], w, len(X[start:end]))
            w -= learning_rate * g
    return w