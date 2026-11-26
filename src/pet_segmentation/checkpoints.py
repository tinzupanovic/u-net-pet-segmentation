from pathlib import Path
import tempfile

import torch

from .constants import CLASS_NAMES, IMAGE_SIZE
from .models import create_model


def model_name(checkpoint):
    keys = checkpoint["model_state_dict"]
    if "stem.0.weight" in keys:
        return "resnet18"
    if "enc1.block.0.weight" in keys:
        return "scratch"
    raise ValueError("Checkpoint does not match either supported architecture.")


def image_size(checkpoint):
    size = checkpoint.get("image_size", IMAGE_SIZE)
    if isinstance(size, (list, tuple)):
        if len(size) != 2 or size[0] != size[1]:
            raise ValueError("Only square checkpoint image sizes are supported.")
        size = size[0]
    size = int(size)
    if size < 32 or size % 32:
        raise ValueError("Image size must be a positive multiple of 32.")
    return size


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint.get("class_names", CLASS_NAMES)) != CLASS_NAMES:
        raise ValueError("Checkpoint class order differs from Pet/Background/Border.")
    model_name(checkpoint)
    image_size(checkpoint)
    return checkpoint


def load_model(path, device):
    checkpoint = read_checkpoint(path)
    name = model_name(checkpoint)
    model = create_model(name, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def save_checkpoint(path, checkpoint):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}.")
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_history(checkpoint):
    if "history" in checkpoint:
        return list(checkpoint["history"])
    return [{key: checkpoint[key] for key in (
        "epoch", "train_loss", "val_loss", "val_iou", "val_dice",
    )}]


def best_available_checkpoint(resume_path, checkpoint):
    """Include earlier, still-available notebook checkpoints when resuming."""
    resume_path = Path(resume_path).resolve()
    candidates = []
    for record in checkpoint_history(checkpoint):
        epoch = record["epoch"]
        paths = [resume_path] if epoch == checkpoint["epoch"] else []
        paths += [resume_path.parent / filename for filename in (
            f"epoch_{epoch:03d}.pt", f"baseline_epoch_{epoch:02d}.pt",
            f"resnet18_unet_epoch_{epoch:02d}.pt",
        )]
        for path in paths:
            if path.is_file():
                candidates.append({
                    "epoch": epoch, "mean_iou": sum(record["val_iou"]) / 3,
                    "checkpoint": str(path.resolve()),
                })
                break
    saved_best = checkpoint.get("best")
    if saved_best:
        path = Path(saved_best["checkpoint"])
        if not path.is_absolute():
            path = resume_path.parent / path
        if path.is_file():
            candidates.append({**saved_best, "checkpoint": str(path.resolve())})
    return max(candidates, key=lambda item: item["mean_iou"]) if candidates else None
