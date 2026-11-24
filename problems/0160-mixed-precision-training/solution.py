import numpy as np

class MixedPrecision:
    def __init__(self, loss_scale=1024.0):
        # Initialize loss scaling factor
        self.scale_factor = loss_scale
    
    def forward(self, weights, inputs, targets):
        # Perform forward pass with float16, return scaled loss as a Python float
        w = np.asarray(weights, dtype=np.float16)
        X = np.asarray(inputs, dtype=np.float16)
        y = np.asarray(targets, dtype=np.float16)
        y_pred = X @ w
        loss = np.mean((y - y_pred)**2) * self.scale_factor
        return float(loss)
    
    def backward(self, gradients):
        gradients = np.asarray(gradients)

        if not np.isfinite(gradients).all():
            return np.zeros(gradients.shape, dtype=np.float32)

        return gradients.astype(np.float32) / np.float32(self.scale_factor)