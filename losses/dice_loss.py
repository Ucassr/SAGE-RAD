import torch


def binary_dice_loss(probabilities, target, valid, smooth=1.0):
    """Batch-aggregated foreground Dice; ignored pixels have zero gradient."""
    if not valid.any():
        return probabilities.sum() * 0.0
    p, y = probabilities[valid].float(), target[valid].float()
    return 1.0 - (2.0 * (p * y).sum() + smooth) / (p.sum() + y.sum() + smooth)
