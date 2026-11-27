import numpy as np
def simulate_markov_chain(transition_matrix, initial_state, num_steps):
    res = [initial_state]
    n_states = transition_matrix.shape[0]
    state = initial_state
    for _ in range(num_steps):
        state = np.random.choice(n_states, p=transition_matrix[state])
        res.append(state)
    return res