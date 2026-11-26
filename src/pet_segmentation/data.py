from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .constants import IMAGE_SIZE


def prepare_image(image, image_size=IMAGE_SIZE):
    image = TF.resize(image.convert("RGB"), [image_size, image_size], antialias=True)
    return TF.to_tensor(image)


class PetSegmentationDataset(Dataset):
    def __init__(self, dataset, image_size=IMAGE_SIZE):
        self.dataset = dataset
        self.image_size = image_size

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, mask = self.dataset[index]
        image = prepare_image(image, self.image_size)
        mask = TF.resize(
            mask, [self.image_size, self.image_size],
            interpolation=InterpolationMode.NEAREST,
        )
        target = torch.from_numpy(np.array(mask).astype(np.int64) - 1)
        return image, target


def load_dataset(root, split, image_size=IMAGE_SIZE, download=False):
    raw = OxfordIIITPet(
        root=Path(root), split=split, target_types="segmentation", download=download,
    )
    return PetSegmentationDataset(raw, image_size)


def training_split(dataset, seed=42, indices=None):
    if indices is None:
        train_size = int(0.8 * len(dataset))
        return random_split(
            dataset, [train_size, len(dataset) - train_size],
            generator=torch.Generator().manual_seed(seed),
        )
    train_indices, val_indices = indices
    joined = list(train_indices) + list(val_indices)
    if not train_indices or not val_indices or sorted(joined) != list(range(len(dataset))):
        raise ValueError("Checkpoint indices must partition the entire trainval dataset without overlap.")
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def make_loader(dataset, batch_size=8, shuffle=False, workers=0, generator=None):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=workers, generator=generator,
    )
