import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from .checkpoints import (
    best_available_checkpoint, checkpoint_history, image_size, model_name,
    read_checkpoint, save_checkpoint,
)
from .constants import CLASS_NAMES
from .data import load_dataset, make_loader, training_split
from .engine import evaluate, train_one_epoch
from .models import MODEL_NAMES, create_model
from .runtime import build_optimizer, seed_everything, select_device


def parser():
    command = argparse.ArgumentParser(description="Train a scratch or pretrained-encoder U-Net.")
    command.add_argument("--model", choices=MODEL_NAMES, required=True)
    command.add_argument("--data-dir", type=Path, default=Path("data"))
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--epochs", type=int, default=3, help="Total completed epochs, including resumed epochs.")
    command.add_argument("--batch-size", type=int, default=8)
    command.add_argument("--image-size", type=int, default=256)
    command.add_argument("--lr", type=float, default=1e-3, help="Scratch/decoder learning rate for a new run.")
    command.add_argument("--encoder-lr", type=float, default=1e-4)
    command.add_argument("--weight-decay", type=float, default=0.01)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--workers", type=int, default=0)
    command.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    command.add_argument("--resume", type=Path)
    command.add_argument("--download", action="store_true", help="Allow downloading the Oxford dataset.")
    return command


def run(args):
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("Epochs/batch size must be positive and workers nonnegative.")
    if args.image_size < 32 or args.image_size % 32:
        raise ValueError("Image size must be a positive multiple of 32.")
    if min(args.lr, args.encoder_lr) <= 0 or args.weight_decay < 0:
        raise ValueError("Learning rates must be positive and weight decay nonnegative.")
    output_dir = args.output_dir.resolve()
    if not args.resume and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Choose an empty output directory for a new run, or use --resume.")
    device = select_device(args.device)
    seed_everything(args.seed)
    checkpoint = read_checkpoint(args.resume) if args.resume else None
    if checkpoint and (model_name(checkpoint) != args.model or image_size(checkpoint) != args.image_size):
        raise ValueError("Model and image size must match the resume checkpoint.")
    if checkpoint and checkpoint["epoch"] > args.epochs:
        raise ValueError("Resume checkpoint is beyond the requested final epoch.")
    dataset = load_dataset(args.data_dir, "trainval", args.image_size, args.download)
    indices = (checkpoint["train_indices"], checkpoint["val_indices"]) if checkpoint else None
    train_set, val_set = training_split(dataset, args.seed, indices)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = make_loader(train_set, args.batch_size, True, args.workers, generator)
    val_loader = make_loader(val_set, args.batch_size, False, args.workers)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(output_dir / "torch_cache"))
    model = create_model(args.model, pretrained=checkpoint is None and args.model == "resnet18").to(device)
    optimizer = build_optimizer(model, args.model, args.lr, args.encoder_lr, args.weight_decay)
    history, completed, best = [], 0, None
    if checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = checkpoint_history(checkpoint)
        completed = checkpoint["epoch"]
        best = best_available_checkpoint(args.resume, checkpoint)
        if "loader_rng_state" in checkpoint:
            generator.set_state(checkpoint["loader_rng_state"])
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "mps" and "mps_rng_state" in checkpoint:
            torch.mps.set_rng_state(checkpoint["mps_rng_state"])
        if device.type == "cuda" and "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        print(f"Resumed epoch {completed}; saved optimizer settings restored.", flush=True)
    del checkpoint
    config = {
        "model": args.model, "image_size": args.image_size, "batch_size": args.batch_size,
        "seed": args.seed, "workers": args.workers, "device": str(device),
        "learning_rates": [group["lr"] for group in optimizer.param_groups],
        "weight_decay": optimizer.param_groups[0]["weight_decay"],
        "class_names": CLASS_NAMES, "torch_version": str(torch.__version__),
        "resume_from": str(args.resume.resolve()) if args.resume else None,
    }
    print(f"{args.model} on {device}; train={len(train_set)}, validation={len(val_set)}", flush=True)
    for epoch in range(completed + 1, args.epochs + 1):
        destination = output_dir / f"epoch_{epoch:03d}.pt"
        if destination.exists():
            raise FileExistsError(destination)
        print(f"Starting epoch {epoch}/{args.epochs}", flush=True)
        start = perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        validation = evaluate(model, val_loader, device)
        record = {
            "epoch": epoch, "train_loss": train_loss, "val_loss": validation["loss"],
            "val_iou": validation["iou"], "val_dice": validation["dice"],
            "validation": validation, "epoch_seconds": perf_counter() - start,
        }
        history.append(record)
        if best is None or validation["mean_iou"] > best["mean_iou"]:
            best = {"epoch": epoch, "mean_iou": validation["mean_iou"], "checkpoint": destination.name}
        state = {
            "epoch": epoch, "model_name": args.model, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "history": history,
            "class_names": CLASS_NAMES, "image_size": args.image_size,
            "train_indices": list(train_set.indices), "val_indices": list(val_set.indices),
            "config": config, "best": best, "torch_rng_state": torch.get_rng_state(),
            "loader_rng_state": generator.get_state(),
        }
        if device.type == "mps":
            state["mps_rng_state"] = torch.mps.get_rng_state()
        if device.type == "cuda":
            state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        save_checkpoint(destination, state)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        (output_dir / "best.json").write_text(json.dumps(best, indent=2) + "\n")
        (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        print(
            f"Epoch {epoch}: train={train_loss:.4f} val={validation['loss']:.4f} "
            f"mIoU={validation['mean_iou']:.4f} ({record['epoch_seconds'] / 60:.1f} min)",
            flush=True,
        )
    return history


def main(argv=None):
    command = parser()
    try:
        run(command.parse_args(argv))
    except (ValueError, FileExistsError, FileNotFoundError, RuntimeError) as error:
        command.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
