import numpy as np

class LSTM:
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Initialize weights and biases
        self.Wf = np.random.randn(hidden_size, input_size + hidden_size)
        self.Wi = np.random.randn(hidden_size, input_size + hidden_size)
        self.Wc = np.random.randn(hidden_size, input_size + hidden_size)
        self.Wo = np.random.randn(hidden_size, input_size + hidden_size)

        self.bf = np.zeros(hidden_size)
        self.bi = np.zeros(hidden_size)
        self.bc = np.zeros(hidden_size)
        self.bo = np.zeros(hidden_size)

    def sigmoid(self, z):
        return np.exp(-np.logaddexp(0, -z))

    def forward(self, x, initial_hidden_state, initial_cell_state):
        """
        Processes a sequence of inputs and returns the hidden states, final hidden state, and final cell state.
        """
        T = x.shape[0]
        h_d = self.hidden_size
        hidden_states = np.zeros((T, h_d))
        h = initial_hidden_state.ravel()
        c = initial_cell_state.ravel()
        for t in range(T):
            zt = np.concatenate([h, x[t].ravel()])
            ft = self.sigmoid(self.Wf @ zt + self.bf.ravel())
            it = self.sigmoid(self.Wi @ zt + self.bi.ravel())
            ct_tilde = np.tanh(self.Wc @ zt + self.bc.ravel())
            ot = self.sigmoid(self.Wo @ zt + self.bo.ravel())
            c = ft * c + it * ct_tilde
            h = ot * np.tanh(c)
            hidden_states[t] = h
        return hidden_states[:, :, None], h[:, None], c[:, None]  
        
