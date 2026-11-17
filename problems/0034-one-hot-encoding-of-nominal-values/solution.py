import numpy as np

def to_categorical(x, n_col=None):
    if n_col is None:
        n_col = np.max(x) + 1
    category = np.arange(n_col)
    one_hot = (x[:, None] == category[None, :]).astype(np.int64)
    return one_hot