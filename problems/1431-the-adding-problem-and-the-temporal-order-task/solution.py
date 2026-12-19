import numpy as np


def adding_problem(n, T, rng):
    # TODO: X (n, T, 2) with uniform values and two markers per sequence; y (n, 1) = sum of marked values
    X = np.zeros((n, T, 2), dtype=np.float64)

    for i in range(n):
        X[i, :, 0] = rng.random(T)
        p1, p2 = rng.choice(T, size=2, replace=False)
        X[i, [p1, p2], 1] = 1.0
    y = np.sum(np.prod(X, axis=-1), axis=1, keepdims=True)
    return X, y

def adding_baseline_mse(y):
    # TODO: variance of y, rounded to 4
    return round(float(np.var(y)), 4)


def temporal_order(n, T, rng):
    # TODO: distractors 0..3, X=4 / Y=5 in each half; labels XX=0, XY=1, YX=2, YY=3
    S = np.zeros((n, T), dtype=np.int64)
    labels = np.zeros(n, dtype=np.int64)
    for i in range(n):
        S[i] = rng.integers(0, 4, size=T)
        p1 = rng.integers(0, T // 2)
        p2 = rng.integers(T // 2, T)
        a = rng.integers(4, 6)
        b = rng.integers(4, 6)
        S[i, p1] = a 
        S[i, p2] = b 
        labels[i] = (a - 4) * 2 + (b - 4)
    return S, labels

def one_hot(S, n_symbols):
    # TODO: (n, T, n_symbols) float array
    return np.eye(n_symbols, dtype=np.float64)[S]


def chance_accuracy(labels):
    # TODO: majority-class accuracy rounded to 4
    counts = np.bincount(labels)
    return round(float(np.max(counts) / len(labels)), 4)
