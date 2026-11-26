import torch
from torch import nn

from .metrics import confusion_matrix, segmentation_metrics


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    loss_sum, count = 0.0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), targets)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * images.shape[0]
        count += images.shape[0]
    if count == 0:
        raise ValueError("The training loader is empty.")
    return loss_sum / count


@torch.no_grad()
def evaluate(model, loader, device, image_scores=False, progress=False):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    confusion = torch.zeros(3, 3, dtype=torch.long)
    per_image = []
    loss_sum, count = 0.0, 0
    for batch_number, (images, targets) in enumerate(loader, start=1):
        logits = model(images.to(device))
        loss_sum += criterion(logits, targets.to(device)).item() * images.shape[0]
        predictions = logits.argmax(dim=1).cpu()
        if image_scores:
            for target, prediction in zip(targets, predictions):
                counts = confusion_matrix(target, prediction)
                confusion += counts
                per_image.append(segmentation_metrics(counts)["iou"].mean().item())
        else:
            confusion += confusion_matrix(targets, predictions)
        count += images.shape[0]
        if progress and (batch_number % 100 == 0 or batch_number == len(loader)):
            print(f"Evaluated {count}/{len(loader.dataset)} images", flush=True)
    if count == 0:
        raise ValueError("The evaluation loader is empty.")
    metrics = segmentation_metrics(confusion)
    result = {
        "loss": loss_sum / count, "images": count,
        "confusion_matrix": confusion.tolist(),
        "predicted_counts": confusion.sum(dim=0).tolist(),
        "target_counts": confusion.sum(dim=1).tolist(),
        **{key: values.tolist() for key, values in metrics.items()},
        "mean_iou": metrics["iou"].mean().item(),
        "mean_dice": metrics["dice"].mean().item(),
    }
    if image_scores:
        result["per_image_mean_iou"] = per_image
    return result
