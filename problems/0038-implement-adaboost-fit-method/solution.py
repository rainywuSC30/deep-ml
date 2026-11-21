import numpy as np
import math

def adaboost_fit(X, y, n_clf):
    n_samples, n_features = np.shape(X)
    w = np.full(n_samples, (1 / n_samples))
    clfs = []
    for _ in range(n_clf):
        best_error = np.inf
        for j in range(n_features):
            vals = np.sort(np.unique(X[:, j]))
            for t in vals:
                polarity = 1
                h = np.where(X[:, j] >= t, 1, -1)
                error = w[h != y].sum()
                if error > 0.5:
                    polarity = -1
                    h = -h
                    error = 1 - error
                if error < best_error:
                    best_error = error
                    best_polarity = polarity
                    best_threshold = t
                    best_feature = j 
                    best_h = h
        alpha = 0.5 * np.log((1 - best_error) / (best_error + 1e-10))
        w *= np.exp(-alpha * y * best_h)
        w /= np.sum(w)
        clfs.append({
            "polarity": best_polarity,
            "threshold": best_threshold,
            "feature_index": best_feature,
            "alpha": alpha
        })
    return clfs
            
            
    
    