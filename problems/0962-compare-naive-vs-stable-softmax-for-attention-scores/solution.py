import numpy as np


def compare_softmax(scores: list) -> dict:
    """Compare naive and numerically stable softmax."""
    scores = np.asarray(scores, dtype=np.float32)

    with np.errstate(over="ignore"):
        naive_exp = np.exp(scores)
        naive_sum = naive_exp.sum()

    if np.isfinite(naive_sum) and naive_sum > 0:
        naive = naive_exp / naive_sum
    else:
        naive = np.full(scores.shape, np.nan)

    stable_exp = np.exp(scores - scores.max())
    stable = stable_exp / stable_exp.sum()

    naive_values = [round(value, 6) for value in naive.tolist()]
    stable_values = [round(value, 6) for value in stable.tolist()]
    differences = np.abs(np.asarray(naive_values) - np.asarray(stable_values))

    return {
        "naive": naive_values,
        "stable": stable_values,
        "max_abs_diff": float(differences.max()),
    }