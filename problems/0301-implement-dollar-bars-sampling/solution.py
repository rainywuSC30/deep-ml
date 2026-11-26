def dollar_bars(trades: list, dollar_threshold: float) -> list:
    """
    Generate dollar bars from trade data.
    
    Args:
        trades: List of tuples (price, volume) representing individual trades
        dollar_threshold: Dollar amount threshold for creating a new bar
        
    Returns:
        List of dollar bars as tuples (open, high, low, close, volume, dollar_value)
    """
    res = []
    agg_v = 0
    p_open = None
    for p, v in trades:
        if p_open is None:
            p_open, high, low, close, volume = p, p, p, p, 0
        agg_v += p * v
        volume += v
        high = max(high, p)
        low = min(low, p)
        close = p
        if agg_v >= dollar_threshold:
            res.append((p_open, high, low, close, volume, agg_v))
            p_open = None
            agg_v = 0
    return res
        
        