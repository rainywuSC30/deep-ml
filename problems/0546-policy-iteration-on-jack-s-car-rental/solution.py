import numpy as np
from math import factorial, exp

def jacks_car_rental(max_cars, max_move, rental_credit, move_cost,
                     request_lambda, return_lambda, gamma,
                     poisson_upper_bound=11, theta=0.01):
    """
    Solve a simplified car rental MDP using policy iteration.
    
    Args:
        max_cars: int, maximum cars at each location
        max_move: int, maximum cars moved per night
        rental_credit: float, revenue per rental
        move_cost: float, cost per car moved
        request_lambda: tuple (lambda1, lambda2) for Poisson request rates
        return_lambda: tuple (lambda1, lambda2) for Poisson return rates
        gamma: float, discount factor
        poisson_upper_bound: int, Poisson truncation (default 11)
        theta: float, policy evaluation convergence threshold (default 0.01)
    
    Returns:
        tuple: (policy, value, num_iterations)
            policy: list of lists of int, optimal cars to move from loc1 to loc2
            value: list of lists of float, rounded to 2 decimals
            num_iterations: int, number of policy improvement steps
    """
    n = max_cars + 1
    V = np.zeros((n, n))
    policy = np.zeros((n, n), dtype=int)
    def poisson_probs(lam):
        return np.array([
            exp(-lam) * lam**k / factorial(k) 
            for k in range(poisson_upper_bound)
        ])
    def build_transition(req_lam, ret_lam):
        req_prob = poisson_probs(req_lam)
        ret_prob = poisson_probs(ret_lam)
        prob = req_prob[:, None] * ret_prob[None, :]
        cars = np.arange(n)[:, None, None]
        req = np.arange(poisson_upper_bound)[None, :, None]
        ret = np.arange(poisson_upper_bound)[None, None, :]
        rented = np.minimum(cars, req)
        next_cars = np.minimum(
            cars - rented + ret,
            max_cars
        )
        P = np.zeros((n, n))
        np.add.at(P, (cars, next_cars), prob)
        R = rental_credit * np.sum(prob * rented, axis=(1,2))
        return P, R 
    
    P1, R1 = build_transition(request_lambda[0], return_lambda[0])
    P2, R2 = build_transition(request_lambda[1], return_lambda[1])
    mass1 = P1.sum(axis=1)
    mass2 = P2.sum(axis=1)
    R = (R1[:, None] * mass2[None, :] + mass1[:, None] * R2[None, :])
    i, j = np.indices((n, n))
    actions = np.arange(-max_move, max_move + 1)
    cars1 = i[:, :, None] - actions
    cars2 = j[:, :, None] + actions
    valid = (
        (cars1 >= 0) & (cars1 <= max_cars)
        & (cars2 >= 0) & (cars2 <= max_cars)
    )
    cars1 = np.clip(cars1, 0, max_cars)
    cars2 = np.clip(cars2, 0, max_cars)
    num_iterations =0
    while True:
        delta = np.inf 
        state1 = i - policy
        state2 = j + policy
        while delta >= theta:
            expected_V = P1 @ V @ P2.T
            V_new = (
                -move_cost * np.abs(policy) + R[state1, state2]
                + gamma * expected_V[state1, state2]
            )
            delta = np.max(np.abs(V_new - V))
            V = V_new
        expected_V = P1 @ V @ P2.T
        Q = (
            -move_cost * np.abs(actions) + R[cars1, cars2]
            + gamma * expected_V[cars1, cars2]
        )
        Q[~valid] = -np.inf
        new_policy = actions[np.argmax(Q, axis=2)]
        num_iterations += 1
        if np.array_equal(policy, new_policy):
            break

        policy = new_policy

    return (
        policy.tolist(),
        np.round(V, 2).tolist(),
        num_iterations
    )

