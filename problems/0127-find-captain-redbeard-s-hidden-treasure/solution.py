def find_treasure(start_x: float) -> float:
    """
    Find the x-coordinate where f(x) = x^4 - 3x^3 + 2 is minimized.

  Returns:
        float: The x-coordinate of the minimum point.
    """
    x = 3
    lr = 0.01
    for i in range(1000):
        g = 4 * x **3 - 9 * x**2
        x -= lr * g
    return x