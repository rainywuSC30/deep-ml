import numpy as np


def rss(X, y, cols):
    # TODO: OLS with intercept on X[:, cols]; return the residual sum of squares
    n, d = X.shape
    D = np.column_stack((np.ones(n), X[:, cols]))
    w, _ , _, _ = np.linalg.lstsq(D, y, rcond=None)
    rss = np.sum((y - D @ w)**2)
    return float(rss)


def forward_stepwise(X, y):
    # TODO: greedy path; models[k] = indices chosen after k steps, in order of addition
    n, p = X.shape
    vis = np.zeros(p, dtype=bool)
    features = np.arange(p)
    chosen = []
    res = [[]]
    for _ in range(p):
        min_rss = np.inf
        selected = -1
        for d in features[~vis]:
            cols = chosen + [int(d)]
            rss_val = rss(X, y, cols) 
            if rss_val < min_rss: 
                min_rss = rss_val 
                selected = int(d)
        vis[selected] = True
        chosen.append(selected)
        res.append(chosen.copy())
    return res                 
            

def cp_aic_bic(rss_value, n, d, sigma2):
    # TODO: (Cp, AIC, BIC) as defined in the statement, rounded to 4 decimals
    cp = (rss_value + 2 * d * sigma2) / n
    aic = (rss_value + 2 * d * sigma2) / (n * sigma2)
    bic = (rss_value + np.log(n) * d * sigma2) / n
    return float(cp), float(aic), float(bic)


def select_by_bic(X, y):
    # TODO: sigma2 from the full model, BIC along the path, return (sorted best cols, bics)
    n, p = X.shape
    paths = forward_stepwise(X, y)
    cols = [i for i in range(p)]
    rss_full = rss(X, y, cols)
    sigma2 = rss_full / (n - p - 1)
    bics = []
    for path in paths:
        d = len(path) - 1
        rss_val = rss(X, y, path)
        _, _, bic = cp_aic_bic(rss_val, n, d, sigma2)
        bics.append(bic)
    return sorted(paths[np.argmin(bics)]), bics   
