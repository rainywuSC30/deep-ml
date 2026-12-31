import numpy as np

def discounting_aware_is(episodes, pi, b, gamma, state, first_visit=True):
    # return (ordinary, weighted)
    numerator, denominator = 0, 0
    n = 0
    for episode in episodes:
        T = len(episode)
        for t, (s, a, r) in enumerate(episode):
            if s != state:
                continue
            R, rho = 0, 1
            n += 1
            for k in range(t, T):
                s, a, r = episode[k]
                R += r
                rho *= pi[s][a] / b[s][a]
                alpha = gamma ** (k - t)
                if k != T - 1:
                    alpha *= (1 - gamma)
                w = alpha * rho
                numerator += w * R 
                denominator += w 
            if first_visit:
                break
    
    ordinary = numerator / n if n else 0
    weighted = numerator / denominator if denominator else 0
    return ordinary, weighted
