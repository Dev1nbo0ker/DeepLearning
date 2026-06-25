import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from config import CLASS_NAMES


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_transforms(image_size: int):
    normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    )
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size + 16, image_size + 16)),
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, eval_transform


def stratified_split(targets, validation_fraction: float, seed: int):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    by_class = defaultdict(list)
    for index, target in enumerate(targets):
        by_class[int(target)].append(index)

    generator = torch.Generator().manual_seed(seed)
    train_indices, validation_indices = [], []
    for indices in by_class.values():
        order = torch.randperm(len(indices), generator=generator).tolist()
        validation_count = max(1, round(len(indices) * validation_fraction))
        validation_indices.extend(indices[i] for i in order[:validation_count])
        train_indices.extend(indices[i] for i in order[validation_count:])
    return sorted(train_indices), sorted(validation_indices)


class TransformSubset(Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        path, target = self.dataset.samples[self.indices[item]]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), target


class FlatTestDataset(Dataset):
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, root: Path, transform):
        self.root = Path(root)
        self.transform = transform
        self.class_to_idx = {name: index for index, name in enumerate(CLASS_NAMES)}
        self.samples = []
        for path in sorted(self.root.iterdir()):
            if not path.is_file() or path.suffix.lower() not in self.EXTENSIONS:
                continue
            label = next(
                (name for name in CLASS_NAMES if path.stem.lower().startswith(name)), None
            )
            if label is None:
                raise ValueError(f"Cannot infer test label from filename: {path.name}")
            self.samples.append((path, self.class_to_idx[label]))
        if not self.samples:
            raise ValueError(f"No test images found in {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), target, path.name


def build_dataloaders(config):
    data_dir = Path(config.data_dir)
    train_dir, test_dir = data_dir / "train", data_dir / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(f"Expected train/ and test/ under {data_dir.resolve()}")

    train_transform, eval_transform = make_transforms(config.image_size)
    base_dataset = datasets.ImageFolder(train_dir)
    if tuple(base_dataset.classes) != CLASS_NAMES:
        raise ValueError(
            f"Expected classes {CLASS_NAMES}, found {tuple(base_dataset.classes)}"
        )
    train_indices, validation_indices = stratified_split(
        base_dataset.targets, config.validation_fraction, config.seed
    )
    train_dataset = TransformSubset(base_dataset, train_indices, train_transform)
    validation_dataset = TransformSubset(base_dataset, validation_indices, eval_transform)
    test_dataset = FlatTestDataset(test_dir, eval_transform)

    common = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **common
    )
    validation_loader = DataLoader(validation_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)
    return train_loader, validation_loader, test_loader
