import ast
import json
from pathlib import Path
import unittest

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from pet_segmentation.models import ResNet18UNet, UNet
from pet_segmentation.runtime import build_optimizer


class ModelTests(unittest.TestCase):
    def test_output_shapes_and_parameter_counts(self):
        for model_class, count in [(UNet, 31_031_875), (ResNet18UNet, 14_342_403)]:
            with self.subTest(model=model_class.__name__), torch.device("meta"):
                model = model_class().eval()
                output = model(torch.zeros(1, 3, 256, 256))
                self.assertEqual(output.shape, (1, 3, 256, 256))
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)

    def test_models_match_notebook_weights_and_predictions(self):
        notebook = json.loads((Path(__file__).resolve().parents[1] / "notebooks/exploration.ipynb").read_text())
        namespace = {"torch": torch, "nn": nn, "resnet18": resnet18, "ResNet18_Weights": ResNet18_Weights}
        for name in ("DoubleConv", "UNet", "ResNet18UNet"):
            definitions = []
            for cell in notebook["cells"]:
                if cell["cell_type"] != "code":
                    continue
                definitions += [node for node in ast.parse("".join(cell["source"])).body
                                if isinstance(node, ast.ClassDef) and node.name == name]
            tree = ast.fix_missing_locations(ast.Module(body=[definitions[-1]], type_ignores=[]))
            exec(compile(tree, "<notebook architecture>", "exec"), namespace)
        image = torch.rand(1, 3, 32, 32)
        for model_class in (UNet, ResNet18UNet):
            with self.subTest(model=model_class.__name__):
                actual = model_class().eval()
                expected = namespace[model_class.__name__]().eval()
                expected.load_state_dict(actual.state_dict(), strict=True)
                with torch.no_grad():
                    torch.testing.assert_close(actual(image), expected(image), rtol=0, atol=0)

    def test_encoder_decoder_parameter_groups_are_disjoint_and_complete(self):
        model = ResNet18UNet()
        optimizer = build_optimizer(model, "resnet18")
        groups = optimizer.param_groups
        self.assertEqual([group["lr"] for group in groups], [1e-4, 1e-3])
        ids = [id(p) for group in groups for p in group["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters()})
        self.assertIn("input_mean", model.state_dict())
        self.assertNotIn("input_mean", dict(model.named_parameters()))
