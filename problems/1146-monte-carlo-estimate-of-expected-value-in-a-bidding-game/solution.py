import numpy as np


def bidding_mc(bid, value, low, high, n, antithetic=False):
    if n < 1:
        raise ValueError("n must be at least 1")

    u = np.empty(n, dtype=float)

    for index in range(1, n + 1):
        bits = index
        weight = 0.5
        point = 0.0

        while bits:
            point += (bits % 2) * weight
            bits //= 2
            weight *= 0.5

        u[index - 1] = point

    width = high - low
    profit = value - bid
    reserves = low + u * width
    payoffs = np.where(bid >= reserves, profit, 0.0)

    if antithetic:
        reflected_reserves = low + (1.0 - u) * width
        reflected_payoffs = np.where(bid >= reflected_reserves, profit, 0.0)
        payoffs = (payoffs + reflected_payoffs) / 2.0

    estimate = float(payoffs.mean())
    standard_error = float(payoffs.std(ddof=1) / np.sqrt(n)) if n >= 2 else 0.0

    return [estimate, standard_error]