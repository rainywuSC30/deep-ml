import numpy as np

def gibbs_softmax_action_selection(q_values: list, temperature: float, seed: int) -> tuple:
    """
    Perform Gibbs softmax (Boltzmann) action selection.

    Args:
        q_values: list of floats, estimated action values
        temperature: float, temperature parameter (tau > 0)
        seed: int, random seed for reproducibility

    Returns:
        tuple: (probabilities as list of floats, selected action as int)
    """
    np.random.seed(seed)
    q_values = np.asarray(q_values, dtype=np.float64)
    mxq = np.max(q_values)
    p = np.exp((q_values - mxq) / temperature)
    gibbs_softmax =  p / np.sum(p)
    return gibbs_softmax.tolist(), np.random.choice(len(q_values), p=gibbs_softmax)
