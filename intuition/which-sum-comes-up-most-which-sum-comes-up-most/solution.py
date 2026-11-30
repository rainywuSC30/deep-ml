import numpy as np
def chance_of_total(total, sides_a, sides_b):
    # total: the sum the two dice should add up to
    # sides_a, sides_b: how many faces each die has (6 for an ordinary die), numbered from 1
    # return the chance that one roll of the two dice adds up to total
    res = 0
    for x in range(1, sides_a + 1):
        for y in range(1, sides_b + 1):
            if x + y == total:
                res += 1 / (sides_a * sides_b)
    return res
