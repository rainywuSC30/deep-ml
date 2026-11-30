import numpy as np

def rnn_forward(input_sequence: list[list[float]], initial_hidden_state: list[float], Wx: list[list[float]], Wh: list[list[float]], b: list[float]) -> list[float]:
    X = np.asarray(input_sequence, dtype=np.float64)
    H = np.asarray(initial_hidden_state, dtype=np.float64)
    Wx = np.asarray(Wx, dtype=np.float64)
    Wh = np.asarray(Wh, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    for x in X:
        H = np.tanh(Wx @ x + Wh @ H + b)
    return np.round(H, 4)