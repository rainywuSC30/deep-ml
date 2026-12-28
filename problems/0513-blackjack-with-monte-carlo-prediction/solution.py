import numpy as np
from collections import defaultdict

def blackjack_mc_prediction(policy_threshold, num_episodes, gamma=1.0, seed=42):
    """
    Estimate state values for simplified Blackjack using first-visit MC prediction.
    
    Args:
        policy_threshold (int): Player sticks when hand sum >= this value
        num_episodes (int): Number of episodes to simulate
        gamma (float): Discount factor (0 <= gamma <= 1)
        seed (int): Random seed for reproducibility
    
    Returns:
        dict: Mapping of (player_sum, dealer_showing, usable_ace) -> estimated value
    """
    np.random.seed(seed)
    def draw_card():
        return min(np.random.randint(1, 14), 10)
    
    def hand_value(hand):
        total = sum(hand)
        usable_ace = 1 in hand and total + 10 <= 21
        if usable_ace:
            total += 10
        return total, bool(usable_ace)
    returns_sum = defaultdict(float)
    returns_count = defaultdict(int)
    for _ in range(num_episodes):
        player = [draw_card(), draw_card()]
        dealer = [draw_card(), draw_card()]
        deal_showing = dealer[0]
        episode = []
        while True:
            player_sum, usable_ace = hand_value(player)
            if player_sum > 21:
                break
            state = (player_sum, deal_showing, usable_ace)
            episode.append(state)
            if player_sum >= policy_threshold:
                break
            player.append(draw_card())
        if player_sum > 21:
            reward = -1
        else:
            dealer_sum, _ = hand_value(dealer)
            while dealer_sum < 17:
                    dealer.append(draw_card())
                    dealer_sum, _ = hand_value(dealer)
            if dealer_sum > 21 or player_sum > dealer_sum:
                reward = 1
            elif player_sum < dealer_sum:
                reward = -1
            else:
                reward = 0
        visited = set()
        T = len(episode)
        for t, state in enumerate(episode):
            if state in visited:
                continue
            visited.add(state)
            G = gamma ** (T - 1 - t) * reward
            returns_sum[state] += G
            returns_count[state] += 1
    V = {
        state: returns_sum[state] / returns_count[state]
        for state in returns_sum
    }

    return V

