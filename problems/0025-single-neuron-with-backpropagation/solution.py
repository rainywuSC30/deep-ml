import numpy as np

def sigmoid(X):
    return 1 / (1 + np.exp(-X))

def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    n, d = features.shape
    w = initial_weights
    b = initial_bias
    losses = []
    for epoch in range(epochs):
        z = features @ w + b
        s = sigmoid(z)
        loss = np.mean((s - labels)**2)
        losses.append(np.round(loss, 4))
        g_w = 2 / n * features.T @ ((s - labels) * s * (1 - s))
        g_b = 2 / n * np.sum((s - labels) * s * (1 - s))
        w -= learning_rate * g_w
        b -= learning_rate * g_b
    
    return np.round(w, 4).tolist(), np.round(b,4), losses
        