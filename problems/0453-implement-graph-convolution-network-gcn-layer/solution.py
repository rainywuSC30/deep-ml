import numpy as np

def gcn_layer(A: np.ndarray, X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Perform a single GCN layer forward pass.
    
    Args:
        A: Adjacency matrix of shape (N, N)
        X: Node feature matrix of shape (N, F_in)
        W: Weight matrix of shape (F_in, F_out)
        
    Returns:
        Output feature matrix of shape (N, F_out)
    """
    A_tilde = A + np.eye(A.shape[0])
    D_tilde = np.sum(A_tilde, axis=1)**-0.5
    A_tilde_norm = D_tilde[:, None] * A_tilde * D_tilde[None, :]
    return np.maximum(0, A_tilde_norm @ X @ W)