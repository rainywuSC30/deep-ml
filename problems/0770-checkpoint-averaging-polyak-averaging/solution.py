import numpy as np

def average_checkpoints(checkpoints: list) -> dict:
    if not checkpoints: return {}
    return {
        key: np.stack([d[key] for d in checkpoints], axis=0).mean(axis=0).tolist()
        for key in checkpoints[0].keys()
    }
    