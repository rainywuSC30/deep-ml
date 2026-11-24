import numpy as np


def svd_2x2_singular_values(A: np.ndarray) -> tuple:
    """用一次 Jacobi 旋转计算 2×2 实矩阵的 SVD。"""
    A = np.asarray(A, dtype=np.float64)
    if A.shape != (2, 2):
        raise ValueError("A 必须是 2×2 矩阵")

    # 先缩放再构造 A.T @ A，避免平方时溢出。
    scale = np.max(np.abs(A))
    if scale == 0:
        return np.eye(2), np.zeros(2), np.eye(2)

    M = A / scale
    B = M.T @ M

    # 一次旋转将对称矩阵 B 对角化。
    theta = 0.5 * np.arctan2(2 * B[0, 1], B[0, 0] - B[1, 1])
    c, s = np.cos(theta), np.sin(theta)
    V = np.array([[c, -s], [s, c]])

    MV = M @ V
    lengths = np.hypot(MV[0], MV[1])
    if lengths[1] > lengths[0]:
        V = V[:, ::-1]
        MV = MV[:, ::-1]
        lengths = lengths[::-1]

    # 第一列通过归一化得到，第二列用垂直方向补齐。
    u1 = MV[:, 0] / lengths[0]
    u2 = np.array([-u1[1], u1[0]])

    # 用投影确定第二列的符号和对应的奇异值。
    second = u2 @ MV[:, 1]
    if second < 0:
        u2 = -u2

    U = np.column_stack((u1, u2))
    S = scale * np.array([lengths[0], abs(second)])
    return U, S, V.T