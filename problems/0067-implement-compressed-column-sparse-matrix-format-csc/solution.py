import numpy as np
def compressed_col_sparse_matrix(dense_matrix):
    """
    Convert a dense matrix into its Compressed Column Sparse (CSC) representation.

    :param dense_matrix: List of lists representing the dense matrix
    :return: Tuple of (values, row indices, column pointer)
    """
    A = np.asarray(dense_matrix)
    A = A.T
    cols, rows = np.nonzero(A)
    vals = A[cols, rows]
    col_ptr = [0] + np.cumsum(np.count_nonzero(A, axis=1)).tolist()
    return vals.tolist(), rows.tolist(), col_ptr
