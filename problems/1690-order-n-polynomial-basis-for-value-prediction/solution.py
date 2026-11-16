import numpy as np 
from itertools import product

def polynomial_basis(s, n):
    # return the (n+1)**k polynomial features of state s
    k = s.size
    exponents = np.array(list(product(range(n + 1), repeat=k)), dtype=int)
    features = np.prod(s[None, :] ** exponents, axis=1)
    return features

def gradient_mc_poly(samples, n, alpha, n_passes):
    # return the learned weight vector
    num_features = polynomial_basis(samples[0][0], n).size 
    w = np.zeros(num_features, dtype=float)
    for _ in range(n_passes):
        for s, G in samples:
            x = polynomial_basis(s, n)
            prediction = w @ x
            error = G - prediction
            w += alpha * error * x
    return w
    
