import torch

from .constants import NUM_CLASSES


def confusion_matrix(target, prediction):
    target, prediction = target.detach().cpu(), prediction.detach().cpu()
    if target.shape != prediction.shape:
        raise ValueError("Target and prediction shapes must match.")
    pairs = NUM_CLASSES * target.long().flatten() + prediction.long().flatten()
    return torch.bincount(pairs, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)


def segmentation_metrics(confusion):
    counts = confusion.double()
    correct = counts.diag()
    actual = counts.sum(dim=1)
    predicted = counts.sum(dim=0)
    union = actual + predicted - correct
    return {
        "iou": correct / union.clamp(min=1),
        "dice": 2 * correct / (actual + predicted).clamp(min=1),
        "precision": correct / predicted.clamp(min=1),
        "recall": correct / actual.clamp(min=1),
    }
