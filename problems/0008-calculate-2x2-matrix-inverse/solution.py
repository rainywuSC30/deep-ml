def inverse_2x2(matrix: list[list[float]]) -> list[list[float]]:
    import numpy as np
    A = np.array(matrix)
    if np.linalg.det(A) == 0:
        return 'None'
    inverse = np.linalg.inv(A)

	return inverse