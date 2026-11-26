import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .checkpoints import image_size, load_model
from .constants import CLASS_COLORS
from .data import prepare_image
from .runtime import select_device
from .visualization import save_prediction_figure


def parser():
    command = argparse.ArgumentParser(description="Predict a three-class mask for one RGB image.")
    command.add_argument("--checkpoint", type=Path, required=True)
    command.add_argument("--image", type=Path, required=True)
    command.add_argument("--target", type=Path, help="Optional original Oxford trimap, labels 1/2/3.")
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    return command


@torch.no_grad()
def run(args):
    device = select_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    size = image_size(checkpoint)
    del checkpoint
    with Image.open(args.image) as original:
        image = prepare_image(original, size)
    prediction = model(image.unsqueeze(0).to(device)).argmax(dim=1).squeeze(0).cpu()
    target = None
    if args.target:
        with Image.open(args.target) as original_target:
            resized = TF.resize(original_target, [size, size], interpolation=InterpolationMode.NEAREST)
            target = torch.from_numpy(np.array(resized).astype(np.int64) - 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(prediction.numpy().astype(np.uint8)).save(args.output_dir / "prediction.png")
    palette = np.array([tuple(bytes.fromhex(color[1:])) for color in CLASS_COLORS], dtype=np.uint8)
    Image.fromarray(palette[prediction.numpy()]).save(args.output_dir / "prediction_color.png")
    save_prediction_figure(image, prediction, args.output_dir / "preview.png", target)
    print(f"Saved {size}x{size} prediction (class IDs 0/1/2) and preview to {args.output_dir}")
    return prediction


def main(argv=None):
    command = parser()
    try:
        run(command.parse_args(argv))
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as error:
        command.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
