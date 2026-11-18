from typing import Tuple

def early_stopping(val_losses: list[float], patience: int, min_delta: float) -> Tuple[int, int]:
    best_loss = val_losses[0]
    counter = 0
    epoch = 0
    for e, loss in enumerate(val_losses[1:], start=1):
        if best_loss - loss > min_delta:
            best_loss, counter, epoch = loss, 0, e 
        else:
            counter += 1
        if counter >= patience:
            return (e, epoch)
    return (len(val_losses) - 1, epoch)

    