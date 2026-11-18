import numpy as np

def bhattacharyya_distance(p: list[float], q: list[float]) -> float:
    p = np.asarray(p)
    q = np.asarray(q)
    if p.shape[0] == 0 and q.shape[0] == 0 or p.shape[0] != q.shape[0]:
        return 0
    bc = np.sum(np.sqrt(p * q))
    bd = -np.log(bc)
    return bd