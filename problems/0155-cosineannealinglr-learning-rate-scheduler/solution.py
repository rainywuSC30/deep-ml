import math
import numpy as np
class CosineAnnealingLRScheduler:
    def __init__(self, initial_lr, T_max, min_lr):
        # Initialize initial_lr, T_max, and min_lr
        self.lr = initial_lr
        self.tmax = T_max
        self.min_lr = min_lr

    def get_lr(self, epoch):
        # Calculate and return the learning rate for the given epoch, rounded to 4 decimal places
        lr = (self.min_lr + 0.5 * (self.lr - self.min_lr) 
              * (1 + np.cos(np.pi * epoch / self.tmax)) if epoch <= self.tmax else self.min_lr)
        return lr