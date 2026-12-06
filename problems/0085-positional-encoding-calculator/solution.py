import numpy as np

def pos_encoding(position: int, d_model: int):
    # Your code here
    if position == 0 or d_model <= 0:
        return -1
    mat = np.ones((position, d_model))
    mat *= np.arange(position)[:, None]
    w = [10000 ** (2 * (i // 2) / d_model) for i in range(d_model)]
    w = np.asarray(w, dtype=np.float16)
    mat /= w[None, :]
    mat[:, 0::2] = np.sin(mat[:, 0::2])
    mat[:, 1::2] = np.cos(mat[:, 1::2])
    return mat.astype(np.float16)