import numpy as np

def transform_matrix(A: list[list[int|float]], T: list[list[int|float]], S: list[list[int|float]]) -> list[list[int|float]]:
    import numpy as np
    A = np.array(A)
    T = np.array(T)
    S = np.array(S)
    flag = True
    if np.linalg.det(A) == 0 or np.linalg.det(S) == 0:
        flag = False
    transformed_matrix = np.linalg.inv(T) @ A @ S
	return transformed_matrix if flag else -1