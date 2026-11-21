import math
import numpy as np

PI = 3.14159

def power_grid_forecast(consumption_data):
    # 1) Subtract the daily fluctuation (10 * sin(2π * i / 10)) from each data point.
    # 2) Perform linear regression on the detrended data.
    # 3) Predict day 15's base consumption.
    # 4) Add the day 15 fluctuation back.
    # 5) Round, then add a 5% safety margin (rounded up).
    # 6) Return the final integer.
    y = np.asarray(consumption_data, dtype=np.float32) # 消耗
    n = y.shape[0]
    x = np.arange(1, n + 1, 1) # 天
    f = 10 * np.sin(2 * np.pi * x / 10)
    y -= f
    m = ((n * np.sum(x * y) - np.sum(x) * np.sum(y)) / 
         (n * np.sum(x ** 2) - (np.sum(x)) ** 2))
    b = (np.sum(y) - m * np.sum(x)) / n
    base_15 = m * 15 + b
    pred_15 = np.round(base_15 + 10 * np.sin(2 * np.pi * 15 / 10))
    final_15 = np.ceil(1.05 * pred_15)
    return final_15
    