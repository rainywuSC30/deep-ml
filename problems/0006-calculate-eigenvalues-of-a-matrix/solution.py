def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:
	import numpy as np
    A = np.array(matrix)
    eigenvalues,_ = np.linalg.eig(A)
    
    return eigenvalues