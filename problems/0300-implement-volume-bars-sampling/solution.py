import numpy as np

def volume_bars_sampling(prices: np.ndarray, volumes: np.ndarray, volume_threshold: float) -> list:
    """
    Generate volume bars from tick/trade data.
    
    Args:
        prices: Array of trade prices for each trade/tick
        volumes: Array of trade volumes corresponding to each price
        volume_threshold: Volume threshold that triggers formation of a new bar
    
    Returns:
        List of bars, where each bar is [open, high, low, close, total_volume]
        All values rounded to 4 decimal places
    """
    res = []
    n_deals = volumes.shape[0]
    price_open = None
    agg_v = 0
    for p, v in zip(prices, volumes):
        if price_open is None:
            price_open = price_high = price_low = p
        price_high = max(price_high, p)
        price_low = min(price_low, p)
        price_close = p
        agg_v += v
        if agg_v >= volume_threshold:
            res.append([price_open, price_high, price_low, price_close, agg_v])
            price_open = None
            agg_v = 0
    if price_open is not None:
        res.append([price_open, price_high, price_low, price_close, agg_v])
    return res
            