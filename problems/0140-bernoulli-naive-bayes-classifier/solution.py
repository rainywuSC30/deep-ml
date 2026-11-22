import numpy as np

class NaiveBayes():
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing

    def forward(self, X, y):
        n = X.shape[0]
        self.classes, counts = np.unique(y, return_counts=True)
        self.prior = np.log(counts) - np.log(n)
        one_counts = np.stack([
            np.sum(X[y==label], axis=0) for label in self.classes
        ])
        zero_counts = counts[:, None] - one_counts
        alpha = self.smoothing
        log_total = np.log(counts[:, None] + 2 * alpha)
        self.log_p_one = np.log(one_counts + alpha) - log_total
        self.log_p_zero = np.log(zero_counts + alpha) - log_total

    def predict(self, X):
        log_scores = X @ self.log_p_one.T + (1 - X) @ self.log_p_zero.T + self.prior 
        return self.classes[np.argmax(log_scores, axis=1)]