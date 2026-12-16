import numpy as np


def _sigmoid(z):
    # TODO: the logistic function, stable for large negative z
    return np.exp(-np.logaddexp(0, -z))


def init_params(d, h, seed, scale=0.1):
    # TODO: rng.standard_normal matrices * scale in the order Wi, Ui, Wo, Uo, Wg, Ug; zero biases bi, bo, bg
    rng = np.random.default_rng(seed)
    Wi = rng.standard_normal((h, d)) * scale
    Ui = rng.standard_normal((h, h)) * scale
    Wo = rng.standard_normal((h, d)) * scale
    Uo = rng.standard_normal((h, h)) * scale
    Wg = rng.standard_normal((h, d)) * scale
    Ug = rng.standard_normal((h, h)) * scale
    bi = np.zeros(h)
    bo = np.zeros(h)
    bg = np.zeros(h)
    return {
        'Wi': Wi, 'Ui': Ui, 'bi': bi,
        'Wo': Wo, 'Uo': Uo, 'bo': bo,
        'Wg': Wg, 'Ug': Ug, 'bg': bg
    }


def cell_step(x, h_prev, c_prev, params):
    # TODO: gates i, o (sigmoid) and candidate g (tanh); c = c_prev + i * g; h = o * tanh(c); return (h, c, gates)
    Wi, Ui, bi = params['Wi'], params['Ui'], params['bi']
    Wo, Uo, bo = params['Wo'], params['Uo'], params['bo']
    Wg, Ug, bg = params['Wg'], params['Ug'], params['bg']
    i = _sigmoid(Wi @ x + Ui @ h_prev + bi)
    o = _sigmoid(Wo @ x + Uo @ h_prev + bo)
    g = np.tanh(Wg @ x + Ug @ h_prev + bg)
    c = c_prev + i * g 
    h = o * np.tanh(c)
    gates = {'i': i, 'o': o, 'g': g}
    return h, c, gates


def cell_forward(X, params, h0=None, c0=None):
    # TODO: loop over rows of X; return (H, C)
    T = X.shape[0]
    h_d = params['bi'].shape[0]
    h = np.zeros(h_d) if h0 is None else np.asarray(h0)
    c = np.zeros(h_d) if c0 is None else np.asarray(c0)
    H = np.zeros((T, h_d))
    C = np.zeros((T, h_d))
    for i in range(T):
        h, c, _ = cell_step(X[i], h, c, params)
        H[i] = h 
        C[i] = c
    return H, C


def carousel_gain(params, X, k):
    # TODO: dc_T / dc_{T-k} along the cell path for this cell
    return 1
