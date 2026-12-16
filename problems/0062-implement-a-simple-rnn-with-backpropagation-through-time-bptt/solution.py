
import numpy as np
class SimpleRNN:
    def __init__(self, input_size, hidden_size, output_size):
        """
        Initializes the RNN with random weights and zero biases.
        """
        np.random.seed(42)
        self.hidden_size = hidden_size
        self.W_xh = np.random.randn(hidden_size, input_size)*0.01
        self.W_hh = np.random.randn(hidden_size, hidden_size)*0.01
        self.W_hy = np.random.randn(output_size, hidden_size)*0.01
        self.b_h = np.zeros((hidden_size, 1))
        self.b_y = np.zeros((output_size, 1))

    def forward(self, x):
        """
        Forward pass through the RNN for a given sequence of inputs.
        """
        T = x.shape[0]
        self.y_hat = []
        self.ht = [np.zeros((self.hidden_size, 1))]
        for t in range(T):
            xt = x[t].reshape(-1, 1)
            h = np.tanh(self.W_xh @ xt + self.W_hh @ self.ht[-1] + self.b_h)
            self.ht.append(h)
            yt = self.W_hy @ h + self.b_y
            self.y_hat.append(yt)
        return np.stack(self.y_hat, axis=0)

    def backward(self, x, y, learning_rate):
        """
        Backpropagation through time to adjust weights based on error gradient.
        """
        T = x.shape[0]
        y_hat = self.y_hat
        ht = self.ht 
        
        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        dW_hy = np.zeros_like(self.W_hy)
        db_h = np.zeros_like(self.b_h)
        db_y = np.zeros_like(self.b_y)
        
        dh_next = np.zeros((self.hidden_size, 1))
        for t in reversed(range(T)):
            xt = x[t].reshape(-1, 1)
            yt = y[t].reshape(-1, 1)
            h = ht[t + 1]
            h_prev = ht[t]
            
            dy = y_hat[t] - yt
            dW_hy += dy @ h.T 
            db_y += dy
            dh = self.W_hy.T @ dy + dh_next
            dh_raw = dh * (1 - h**2)
            dh_next = self.W_hh.T @ dh_raw
            
            dW_xh += dh_raw @ xt.T 
            dW_hh += dh_raw @ h_prev.T 
            db_h += dh_raw
        self.W_xh -= learning_rate * dW_xh
        self.W_hh -= learning_rate * dW_hh
        self.W_hy -= learning_rate * dW_hy
        self.b_h -= learning_rate * db_h
        self.b_y -= learning_rate * db_y
        
