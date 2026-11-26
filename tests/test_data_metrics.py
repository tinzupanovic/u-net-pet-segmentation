import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import TensorDataset

from pet_segmentation.data import PetSegmentationDataset, make_loader, training_split
from pet_segmentation.engine import evaluate, train_one_epoch
from pet_segmentation.metrics import confusion_matrix, segmentation_metrics


class RawExample:
    def __len__(self):
        return 1

    def __getitem__(self, index):
        labels = np.tile(np.array([1, 2, 3], dtype=np.uint8), (7, 3))
        return Image.new("L", (9, 7), color=128), Image.fromarray(labels)


class DataMetricTests(unittest.TestCase):
    def test_preprocessing_keeps_class_ids_and_converts_rgb(self):
        image, mask = PetSegmentationDataset(RawExample(), image_size=32)[0]
        self.assertEqual(image.shape, (3, 32, 32))
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(mask.shape, (32, 32))
        self.assertEqual(mask.dtype, torch.int64)
        self.assertEqual(torch.unique(mask).tolist(), [0, 1, 2])
        self.assertTrue(0 <= image.min() <= image.max() <= 1)

    def test_split_is_reproducible_and_resume_rejects_overlap(self):
        dataset = list(range(100))
        train, val = training_split(dataset)
        repeated, _ = training_split(dataset)
        self.assertEqual(len(train), 80)
        self.assertEqual(len(val), 20)
        self.assertEqual(train.indices, repeated.indices)
        restored, _ = training_split(dataset, indices=(train.indices, val.indices))
        self.assertEqual(restored.indices, train.indices)
        with self.assertRaises(ValueError):
            training_split(dataset, indices=([0, 1], [1, 2]))

    def test_metrics_and_unequal_last_batch_match_whole_dataset(self):
        targets = torch.tensor([[[0, 1, 1], [2, 2, 2]], [[0, 0, 1], [1, 2, 2]], [[1, 1, 1], [1, 1, 1]]])
        predictions = torch.tensor([[[0, 0, 1], [1, 1, 1]], [[0, 2, 1], [1, 2, 0]], [[1, 1, 1], [1, 1, 1]]])
        logits = torch.nn.functional.one_hot(predictions, 3).permute(0, 3, 1, 2).float() * 4
        loader = make_loader(TensorDataset(logits, targets), batch_size=2)
        result = evaluate(nn.Identity(), loader, "cpu", image_scores=True)
        expected = torch.tensor([[2, 0, 1], [1, 9, 0], [1, 3, 1]])
        self.assertEqual(result["confusion_matrix"], expected.tolist())
        self.assertEqual(confusion_matrix(targets, predictions).tolist(), expected.tolist())
        self.assertAlmostEqual(result["loss"], nn.CrossEntropyLoss()(logits, targets).item(), places=6)
        torch.testing.assert_close(torch.tensor(result["iou"]), torch.tensor([2 / 5, 9 / 13, 1 / 6]))
        self.assertEqual(len(result["per_image_mean_iou"]), 3)
        self.assertAlmostEqual(result["per_image_mean_iou"][-1], 1 / 3)

    def test_absent_classes_are_zero(self):
        for values in segmentation_metrics(torch.zeros(3, 3, dtype=torch.long)).values():
            self.assertEqual(values.tolist(), [0, 0, 0])

    def test_training_updates_parameters_and_evaluation_does_not(self):
        loader = make_loader(TensorDataset(torch.rand(2, 3, 4, 4), torch.zeros(2, 4, 4, dtype=torch.long)), 1)
        model = nn.Conv2d(3, 3, 1)
        before = model.weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        train_one_epoch(model, loader, optimizer, "cpu")
        self.assertFalse(torch.equal(before, model.weight))
        trained = model.weight.detach().clone()
        evaluate(model, loader, "cpu")
        self.assertTrue(torch.equal(trained, model.weight))
        self.assertFalse(model.training)
