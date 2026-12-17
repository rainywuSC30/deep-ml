import torch
import torch.nn as nn

def sigmoid(x):
    return torch.sigmoid(x)

def set_forget_bias(lstm, value):
    # TODO: bias_ih_l0 and bias_hh_l0 forget slices [h:2h] = value / 2 each, under no_grad; return lstm
    H = lstm.hidden_size
    with torch.no_grad():
        lstm.bias_ih_l0[H:2*H].fill_(value/2)
        lstm.bias_hh_l0[H:2*H].fill_(value/2)
    return lstm


def mean_forget_gate(lstm, x):
    # TODO: sigmoid(W_if x_t + b_if + W_hf h_{t-1} + b_hf) averaged over steps and units, rounded to 4
    H = lstm.hidden_size
    with torch.no_grad():
        output, _ = lstm(x)
        h_prev = torch.cat([
            torch.zeros_like(output[:, :1, :]),
            output[:, :-1, :]
        ], dim=1)

        W_if = lstm.weight_ih_l0[H:2*H]
        W_hf = lstm.weight_hh_l0[H:2*H]
        b_if = lstm.bias_ih_l0[H:2*H]
        b_hf = lstm.bias_hh_l0[H:2*H]
        f = sigmoid(x @ W_if.T + b_if + h_prev @ W_hf.T + b_hf)
        return round(f.mean().item(), 4)


def gradient_to_first_input(lstm, x):
    # TODO: norm of d(sum of last hidden output) / d(x[:, 0])
    x_clone = x.detach().clone().requires_grad_(True)
    output, _ = lstm(x_clone)
    grad, = torch.autograd.grad(
        output[:, -1, :].sum(),
        x_clone
    )
    return grad[:, 0, :].norm().item()

def horizon_curve(lstm, x, biases):
    # TODO: gradient_to_first_input after set_forget_bias for each bias, rounded to 6
    res = []
    for bias in biases:
        lstm = set_forget_bias(lstm, bias)
        res.append(gradient_to_first_input(lstm, x))
    return res
