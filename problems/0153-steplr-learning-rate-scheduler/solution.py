class StepLRScheduler:
    def __init__(self, initial_lr, step_size, gamma):
        # Initialize initial_lr, step_size, and gamma
        self.initial_lr, self.step_size, self.gamma = initial_lr, step_size, gamma

    def get_lr(self, epoch):
        # Calculate and return the learning rate for the given epoch
        return self.initial_lr * self.gamma ** ((int)(epoch / self.step_size))