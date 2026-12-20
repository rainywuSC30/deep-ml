import numpy as np

class GradientBandit:
    def __init__(self, num_actions, alpha=0.1):
        """
        num_actions (int): Number of possible actions
        alpha (float): Step size for preference updates
        """
        self.num_actions = num_actions
        self.alpha = alpha
        self.preferences = np.zeros(num_actions)
        self.avg_reward = 0.0
        self.time = 0
    def softmax(self):
        # Compute softmax probabilities from preferences
        softmax = np.exp(self.preferences)
        return softmax / np.sum(softmax)

    def select_action(self):
        # Sample an action according to the softmax distribution
        p = self.softmax()
        return np.random.choice(self.num_actions, p=p)
    def update(self, action, reward):
        # Update action preferences using the gradient ascent update
        self.time += 1
        self.avg_reward += (reward - self.avg_reward) / self.time
        p = self.softmax()
        self.preferences -= self.alpha * (reward - self.avg_reward)
        self.preferences[action] += self.alpha * (reward - self.avg_reward)
