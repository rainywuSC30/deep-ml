REBER = {
    (0, 'B'): 1,
    (1, 'T'): 2,
    (1, 'P'): 3,
    (2, 'S'): 2,
    (2, 'X'): 4,
    (3, 'T'): 3,
    (3, 'V'): 5,
    (4, 'X'): 3,
    (4, 'S'): 6,
    (5, 'P'): 4,
    (5, 'V'): 6,
    (6, 'E'): 7
}

FINAL = 7


def reber_next(state):
    # TODO: sorted symbols allowed from state
    return sorted(symbol for s, symbol in REBER if s == state)


def reber_string(rng):
    # TODO: walk 0 -> 7 choosing rng.integers(0, len(options)) among reber_next(state)
    state = 0
    res = []
    while state != FINAL:
        options = reber_next(state)
        idx = rng.integers(0, len(options))
        symbol = options[idx]
        res.append(symbol)
        state = REBER[(state, symbol)]
    return ''.join(res)

def is_reber(s):
    # TODO: accepted iff the walk ends exactly in state 7
    state = 0
    for symbol in s:
        if (state, symbol) not in REBER:
            return False
        state = REBER[(state, symbol)]
    return state == FINAL

def embedded_reber(rng):
    # TODO: 'B' + T/P (rng.integers(0, 2): 0 -> 'T') + reber_string(rng) + same letter + 'E'
    letter = 'T' if rng.integers(0, 2) == 0 else 'P'
    inner = reber_string(rng)
    return 'B' + letter + inner + letter + 'E'

def is_embedded_reber(s):
    # TODO: shape check, inner is_reber, matching letters
    if len(s) < 4:
        return False
    if s[0] != 'B' or s[-1] != 'E':
        return False
    if s[1] not in ('T', 'P'):
        return False
    if s[1] != s[-2]:
        return False
    return is_reber(s[2: -2])


def next_symbols(prefix):
    # TODO: sorted symbols that may follow a valid, incomplete prefix; [] otherwise
    if len(prefix) == 0: return ['B']
    if prefix[0] != 'B': return []
    if len(prefix) == 1: return ['P', 'T']
    if prefix[1] not in ('P', 'T'): return []
    letter = prefix[1]
    state = 0
    for i in range(2, len(prefix)):
        symbol = prefix[i]
        if state == FINAL:
            if prefix[i:] == letter:
                return ['E']
            return []
        if (state, symbol) not in REBER:
            return []
        state = REBER[(state, symbol)]
    if state == FINAL:
        return [letter]
    return reber_next(state)
