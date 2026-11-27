import numpy as np

def covariance_from_joint_pmf(x_values: list, y_values: list, joint_pmf: np.ndarray) -> float:
    """
    Compute the covariance of X and Y from their joint PMF.
    
    Args:
        x_values: List of possible values for X
        y_values: List of possible values for Y
        joint_pmf: 2D numpy array where joint_pmf[i][j] = P(X=x_values[i], Y=y_values[j])
    
    Returns:
        Covariance of X and Y as a float
    """
    x_values = np.asarray(x_values, dtype=np.float32)
    y_values = np.asarray(y_values, dtype=np.float32)
    px = np.sum(joint_pmf, axis=1)
    py = np.sum(joint_pmf, axis=0)
    EX = np.sum(x_values * px)
    EY = np.sum(y_values * py)
    EXY = np.sum(x_values[:, None] * y_values[None, :] * joint_pmf)
    return EXY - EX * EY