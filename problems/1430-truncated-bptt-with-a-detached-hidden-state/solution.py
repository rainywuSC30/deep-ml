import torch
import torch.nn as nn


def detach_state(state):
    # TODO: (h.detach(), c.detach())
    return state[0].detach(), state[1].detach()


def chunk_stream(x, y, k):
    # TODO: list of (x[:, s:s+k], y[:, s:s+k]) for full chunks only
    chunks = []
    s = 0
    for s in range(0, x.shape[1] - k + 1, k):
        x_chunk = x[:, s:s+k]
        y_chunk = y[:, s:s+k]
        chunks.append((x_chunk, y_chunk))
    return chunks


def train_tbptt(lstm, head, x, y, k, lr, epochs=1):
    # TODO: Adam over both modules; per chunk: forward from the carried state, MSE, backward, step, detach; return losses
    optimizer = torch.optim.Adam(
        list(lstm.parameters()) + list(head.parameters()),
        lr = lr
    )
    losses = []
    for _ in range(epochs):
        state = None # h0
        for x_chunk, y_chunk in chunk_stream(x, y, k):
            # 清空梯度
            optimizer.zero_grad()
            # 前向传播
            output, (h, c) = lstm(x_chunk, state)
            # 预测
            y_chunk_hat = head(output)
            # 计算损失
            loss = nn.functional.mse_loss(y_chunk_hat, y_chunk)
            # 反向传播
            loss.backward()
            # 更新参数
            optimizer.step()
            # 截断梯度，保留状态
            state = (h.detach(), c.detach())
            # 保存损失
            losses.append(loss.item())
    return losses

def grad_reaches_previous_chunk(lstm, head, x, y, k):
    # TODO: two chunks with a detach between them; does the first chunk's input get a gradient?
    x1 = x[:, :k, :].detach().clone().requires_grad_(True)
    x2 = x[:, k:2*k, :]
    y2 = y[:, k:2*k, :]
    _, (h, c) = lstm(x1)
    state = (h.detach(), c.detach())
    output, _ = lstm(x2, state)
    pred = head(output)
    loss = nn.functional.mse_loss(y2, pred)
    loss.backward()
    return x1.grad is not None
