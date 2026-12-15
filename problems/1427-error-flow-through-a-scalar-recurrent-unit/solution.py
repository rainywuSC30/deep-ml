import math
import numpy as np


def activation_derivative(net, act):
    # TODO: sigmoid' = s(1 - s); tanh' = 1 - tanh^2
    if act == 'sigmoid':
        s = 1 / (1 + np.exp(-net))
        return s * (1 - s)
    if act == 'tanh':
        s = np.tanh(net)
        return 1 - s**2


def error_flow(w, nets, act):
    # TODO: product over nets of f'(net) * w
    res = 1
    for net in nets:
        res *= activation_derivative(net, act) * w 
    return res

def critical_weight(act):
    # TODO: 4.0 for sigmoid, 1.0 for tanh
    if act == 'sigmoid':
        return 4.0
    if act == 'tanh':
        return 1.0

def steps_to_decay(factor, threshold):
    # TODO: smallest q >= 1 with factor ** q < threshold; None if factor >= 1
    if factor >= 1:
        return None
    q = 1
    while factor**q >= threshold:
        q += 1
    return q 

def flow_curve(w, net, act, lags):
    # TODO: error_flow at each lag with a constant net, rounded to 6 decimals
    res = []
    for lag in lags:
        res.append(round(error_flow(w, [net] * lag, act), 6))
    return res
