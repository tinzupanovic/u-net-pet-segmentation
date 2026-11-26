import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import TensorDataset

from pet_segmentation import audit, predict, train
from pet_segmentation.__main__ import main
from pet_segmentation.checkpoints import best_available_checkpoint, load_model, save_checkpoint
from pet_segmentation.models import ResNet18UNet


class TinyScratch(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Module()
        self.enc1.block = nn.Sequential(nn.Conv2d(3, 3, 1))

    def forward(self, x):
        return self.enc1.block(x)


class CommandTests(unittest.TestCase):
    def test_legacy_resnet_checkpoint_loads_without_pretrained_download(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resnet18_unet_epoch_03.pt"
            model = ResNet18UNet()
            save_checkpoint(path, {
                "epoch": 3, "model_state_dict": model.state_dict(),
                "image_size": (256, 256), "class_names": ("Pet", "Background", "Border"),
            })
            with patch("torch.hub.load_state_dict_from_url", side_effect=AssertionError("Unexpected download")):
                restored, checkpoint = load_model(path, "cpu")
            self.assertIsInstance(restored, ResNet18UNet)
            self.assertEqual(checkpoint["epoch"], 3)
            torch.testing.assert_close(restored.input_mean, model.input_mean)
            with self.assertRaises(FileExistsError):
                save_checkpoint(path, {})

    def test_tiny_run_resumes_like_uninterrupted_training(self):
        generator = torch.Generator().manual_seed(7)
        dataset = TensorDataset(torch.rand(6, 3, 4, 4, generator=generator), torch.randint(0, 3, (6, 4, 4), generator=generator))
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory) / "resumed"
            args = train.parser().parse_args(["--model", "scratch", "--output-dir", str(output), "--epochs", "1", "--image-size", "32", "--device", "cpu"])
            with patch.object(train, "load_dataset", return_value=dataset), patch.object(train, "create_model", side_effect=lambda *a, **k: TinyScratch()):
                train.run(args)
                args.resume = output / "epoch_001.pt"
                args.epochs = 2
                train.run(args)
                resumed = torch.load(output / "epoch_002.pt", weights_only=True)
                self.assertEqual([row["epoch"] for row in resumed["history"]], [1, 2])
                self.assertTrue((output / "best.json").exists())
                args.resume = None
                args.output_dir = Path(directory) / "uninterrupted"
                train.run(args)
                uninterrupted = torch.load(args.output_dir / "epoch_002.pt", weights_only=True)
            for name, values in resumed["model_state_dict"].items():
                torch.testing.assert_close(values, uninterrupted["model_state_dict"][name], rtol=0, atol=0)
            self.assertEqual(json.loads((output / "config.json").read_text())["learning_rates"], [0.001])

    def test_best_selection_can_keep_earlier_notebook_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for epoch in (2, 3):
                (root / f"baseline_epoch_{epoch:02d}.pt").touch()
            checkpoint = {"epoch": 3, "history": [{"epoch": 2, "val_iou": [0.5, 0.7, 0.01]}, {"epoch": 3, "val_iou": [0.4, 0.7, 0.02]}]}
            self.assertEqual(best_available_checkpoint(root / "baseline_epoch_03.pt", checkpoint)["epoch"], 2)

    def test_prediction_writes_class_ids_and_preview(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            image_path = root / "image.png"
            Image.new("RGB", (40, 20), "gray").save(image_path)
            args = predict.parser().parse_args(["--checkpoint", "unused.pt", "--image", str(image_path), "--output-dir", str(root / "prediction"), "--device", "cpu"])
            model = nn.Conv2d(3, 3, 1).eval()
            with patch.object(predict, "load_model", return_value=(model, {"image_size": 32})):
                prediction = predict.run(args)
            self.assertEqual(prediction.shape, (32, 32))
            with Image.open(args.output_dir / "prediction.png") as mask:
                self.assertTrue(set(np.unique(np.array(mask))).issubset({0, 1, 2}))
            self.assertTrue((args.output_dir / "preview.png").exists())

    def test_native_annotation_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            annotations = Path(directory) / "oxford-iiit-pet" / "annotations"
            (annotations / "trimaps").mkdir(parents=True)
            (annotations / "test.txt").write_text("pet_1 1 1 1\npet_2 1 1 1\n")
            Image.fromarray(np.ones((4, 4), dtype=np.uint8)).save(annotations / "trimaps/pet_1.png")
            Image.fromarray(np.full((4, 4), 2, dtype=np.uint8)).save(annotations / "trimaps/pet_2.png")
            result = audit.audit_annotations(directory)
            self.assertEqual(result["missing_foreground"][0]["image_id"], "pet_2")
            self.assertTrue(result["missing_foreground"][0]["all_background"])

    def test_subcommand_help_is_dispatched(self):
        for command in ("train", "evaluate", "predict", "audit"):
            with self.subTest(command=command), contextlib.redirect_stdout(io.StringIO()) as output:
                with self.assertRaises(SystemExit) as exit:
                    main([command, "--help"])
                self.assertEqual(exit.exception.code, 0)
                self.assertIn("--data-dir" if command != "predict" else "--image", output.getvalue())
