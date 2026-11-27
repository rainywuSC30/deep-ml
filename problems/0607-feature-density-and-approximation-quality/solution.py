import numpy as np

def feature_density_approximation(
    train_states: np.ndarray,
    train_values: np.ndarray,
    test_states: np.ndarray,
    test_values: np.ndarray,
    n_centers: int,
    sigma: float
) -> dict:
    """
    Approximate a value function using RBF features and evaluate quality.
    
    Args:
        train_states: 1D array of training state positions in [0, 1]
        train_values: 1D array of true values at training states
        test_states: 1D array of test state positions in [0, 1]
        test_values: 1D array of true values at test states
        n_centers: number of RBF centers placed uniformly in [0, 1]
        sigma: bandwidth parameter for the RBF features
    
    Returns:
        dict with keys 'centers', 'weights', 'predictions', 'rmse'
    """
    if n_centers == 1:
        centers = np.array([0.5])
    else: centers = np.linspace(0, 1, n_centers)
    phi = np.exp(-(train_states[:, None] - centers)**2 / (2 * sigma**2))
    w = np.linalg.lstsq(phi, train_values, rcond=None)[0]
    phi_test = np.exp(-(test_states[:, None] - centers)**2 / (2 * sigma**2))
    test_pred = phi_test @ w
    rmse = np.sqrt(np.mean((test_pred - test_values)**2))
    return {
        'centers': np.round(centers,4),
        'weights': np.round(w, 4),
        'predictions': test_pred,
        'rmse': np.round(rmse, 4)
    }
    