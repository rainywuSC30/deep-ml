import numpy as np


def _sigmoid(z):
    # TODO: the logistic function
    return np.exp(-np.logaddexp(0, -z))


def lstm_forward(X, Wx, Wh, b, h0, c0):
    # TODO: per step: z = Wx x + Wh h_prev + b -> i, f, o (sigmoid), g (tanh); c = f*c_prev + i*g; h = o*tanh(c)
    #       return (H, C, cache) with cache entries (x, h_prev, c_prev, i, f, o, g, c)
    T, h = X.shape[0], Wx.shape[0] // 4
    H = np.zeros((T, h))
    C = np.zeros((T, h))
    cache = []
    h, c = h0, c0
    for t, x in enumerate(X):
        h_prev = h 
        c_prev = c 

        z = Wx @ x + Wh @ h_prev + b 
        i, f, o, g = np.split(z, 4)
        i = _sigmoid(i)
        f = _sigmoid(f)
        o = _sigmoid(o)
        g = np.tanh(g)
        c = f * c_prev + i * g 
        h = o * np.tanh(c)
        H[t] = h 
        C[t] = c
        cache.append((x, h_prev, c_prev, i, f, o, g, c))
    return H, C, cache
        

def lstm_backward(dH, cache, Wx, Wh):
    # TODO: BPTT from the last step back; return (dWx, dWh, db, dh0, dc0)
    T, hidden_size = dH.shape
    # 初始化梯度参数
    dWx = np.zeros_like(Wx, dtype=np.float64)
    dWh = np.zeros_like(Wh, dtype=np.float64)
    db = np.zeros(4 * hidden_size)
    # 初始化跨时间步传递的梯度
    dh_next = np.zeros(hidden_size)
    dc_next = np.zeros(hidden_size)

    for t in reversed(range(T)):
        x, h_prev, c_prev, i, f, o, g, c = cache[t]
        #1. 隐藏状态总梯度
        dh = dH[t] + dh_next # 没有输出y所以不同乘以 W_hy.T
        #2. 输出门梯度 ？
        tanh_c = np.tanh(c)
        do = dh * tanh_c
        #3. 记忆状态总梯度
        dc = dc_next + dh * o * (1 - tanh_c**2)
        #4. 各门和候选记忆梯度
        df = dc * c_prev
        di = dc * g 
        dg = dc * i 
        # 5.激活函数反向传播
        dzi = di * i * (1 - i)
        dzf = df * f * (1 - f)
        dzo = do * o * (1 - o)
        dzg = dg * (1 - g**2)
        # 6. 拼接梯度
        dz = np.concatenate([dzi, dzf, dzo, dzg])
        # 7.累加参数梯度
        dWx += np.outer(dz, x)
        dWh += np.outer(dz, h_prev)
        db += dz
        #8. 梯度传递至上一时间步
        dh_next = Wh.T @ dz 
        dc_next = dc * f
    
    return dWx, dWh, db, dh_next, dc_next

def sequence_loss(X, Wx, Wh, b, targets):
    # TODO: mean squared error over H vs targets, and dH = 2 (H - targets) / (T h)
    hidden_size = Wh.shape[1]

    h0 = np.zeros(hidden_size)
    c0 = np.zeros(hidden_size)
    H, C, cache = lstm_forward(X, Wx, Wh, b, h0, c0)

    loss = np.mean((H - targets)**2)
    dH = 2 * (H - targets) / H.size

    return float(loss), dH
