import argparse
import json
from pathlib import Path

from torch.utils.data import Subset

from .checkpoints import image_size, load_model, model_name
from .constants import CLASS_NAMES
from .data import load_dataset, make_loader
from .engine import evaluate
from .runtime import select_device


def parser():
    command = argparse.ArgumentParser(description="Evaluate a validation-selected checkpoint.")
    command.add_argument("--checkpoint", type=Path, required=True)
    command.add_argument("--data-dir", type=Path, default=Path("data"))
    command.add_argument("--split", choices=("val", "test"), default="test")
    command.add_argument("--batch-size", type=int, default=8)
    command.add_argument("--workers", type=int, default=0)
    command.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    command.add_argument("--per-image", action="store_true", help="Include per-image macro IoU for error analysis.")
    command.add_argument("--download", action="store_true")
    command.add_argument("--output", type=Path, help="Save JSON in addition to printing it.")
    return command


def run(args):
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("Batch size must be positive and workers nonnegative.")
    device = select_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    name, size, epoch = model_name(checkpoint), image_size(checkpoint), checkpoint["epoch"]
    raw_split = "trainval" if args.split == "val" else "test"
    dataset = load_dataset(args.data_dir, raw_split, size, args.download)
    image_ids = [line.split()[0] for line in (
        args.data_dir / "oxford-iiit-pet" / "annotations" / f"{raw_split}.txt"
    ).read_text().splitlines()]
    if args.split == "val":
        indices = checkpoint["val_indices"]
        dataset = Subset(dataset, indices)
        image_ids = [image_ids[index] for index in indices]
    del checkpoint
    loader = make_loader(dataset, args.batch_size, workers=args.workers)
    result = evaluate(model, loader, device, image_scores=args.per_image, progress=True)
    result.update({
        "model": name, "checkpoint": str(args.checkpoint), "epoch": epoch,
        "split": args.split, "class_names": CLASS_NAMES, "image_size": size,
        "annotation_exclusions": [],
    })
    if args.per_image:
        result["image_ids"] = image_ids
    serialized = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized)
    summary = {key: value for key, value in result.items() if key not in ("per_image_mean_iou", "image_ids")}
    print(json.dumps(summary, indent=2))
    return result


def main(argv=None):
    command = parser()
    try:
        run(command.parse_args(argv))
    except (ValueError, FileNotFoundError, RuntimeError, KeyError) as error:
        command.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
