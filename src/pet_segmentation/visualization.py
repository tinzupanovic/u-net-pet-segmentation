from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from .constants import CLASS_COLORS, CLASS_NAMES


def save_prediction_figure(image, prediction, path, target=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    panels = [(image.permute(1, 2, 0).cpu().numpy(), "RGB input")]
    if target is not None:
        panels.append((target.cpu().numpy(), "Ground truth"))
    panels.append((prediction.cpu().numpy(), "Prediction"))
    figure, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    cmap = ListedColormap(CLASS_COLORS)
    for index, (data, title) in enumerate(panels):
        if index == 0:
            axes[index].imshow(data)
        else:
            axes[index].imshow(data, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        axes[index].set_title(title)
        axes[index].axis("off")
    figure.suptitle(" | ".join(f"{index}: {name}" for index, name in enumerate(CLASS_NAMES)))
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def save_loss_curves(history, path):
    figure, axis = plt.subplots(figsize=(6, 4))
    epochs = [record["epoch"] for record in history]
    axis.plot(epochs, [record["train_loss"] for record in history], "o-", label="Train")
    axis.plot(epochs, [record["val_loss"] for record in history], "o-", label="Validation")
    axis.set(xlabel="Epoch", ylabel="Cross-entropy loss", xticks=epochs)
    axis.legend()
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)
