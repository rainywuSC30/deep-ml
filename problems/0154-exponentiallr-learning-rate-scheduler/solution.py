import numpy as np
class ExponentialLRScheduler:
    def __init__(self, initial_lr, gamma):
        # Initialize initial_lr and gamma
        self.lr = initial_lr
        self.gamma = gamma

    def get_lr(self, epoch):
        # Calculate and return the learning rate for the given epoch
        return np.round(self.lr * self.gamma**epoch, 4)