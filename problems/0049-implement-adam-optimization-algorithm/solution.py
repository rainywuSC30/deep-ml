import numpy as np

def adam_optimizer(f, grad, x0, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, num_iterations=10):
    # Note: `f` is accepted only for interface parity with the PyTorch/Tinygrad
    # variants, which derive gradients from it via autograd. This version uses
    # `grad` only — the objective value `f` is never evaluated.
    theta = np.array(x0, dtype=np.float32, copy=True)
    m = np.zeros_like(theta, dtype=np.float64)
    v = np.zeros_like(theta, dtype=np.float64)
    t = 0
    for _ in range(num_iterations):
        t += 1
        gt = grad(theta)
        m = beta1 * m + (1 - beta1) * gt
        v = beta2 * v + (1 - beta2) * gt**2
        mt = m / (1 - beta1 ** t)
        vt = v / (1 - beta2 ** t)
        theta = theta - learning_rate * mt / (np.sqrt(vt) + epsilon)
    return theta
    