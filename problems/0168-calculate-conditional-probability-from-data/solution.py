from collections import defaultdict
def conditional_probability(data, x, y):
    """
    Returns the probability P(Y=y|X=x) from list of (X, Y) pairs.
    Args:
      data: List of (X, Y) tuples
      x: value of X to condition on
      y: value of Y to check
    Returns:
      float: conditional probability, rounded to 4 decimal places
    """
    d = defaultdict(lambda: defaultdict(int))
    for i, j in data:
      d[i][j] += 1
    if x not in d:
      return 0
    sm = 0
    return d[x][y] / sum(d[x].values())