import numpy as np

def compressed_row_sparse_matrix(dense_matrix):
    A = np.asarray(dense_matrix)
    rows, cols = np.nonzero(A)
    vals = A[rows, cols]
    row_ptr = np.concatenate(
        [[0],
        np.cumsum(np.count_nonzero(A, axis=1))]
    )
    return vals, cols, row_ptr