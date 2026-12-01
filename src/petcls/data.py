"""Oxford-IIIT Pet: 37 cat and dog breeds, ~7.4k photos."""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def train_transform(size: int = 224):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform(size: int = 224):
    return transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_loaders(root="data", batch_size=64, val_frac=0.1, seed=42, num_workers=2):
    """The official 'trainval' split is cut into train/val; the official 'test' split stays untouched."""
    full_train = datasets.OxfordIIITPet(root, split="trainval", transform=train_transform(), download=True)
    full_val = datasets.OxfordIIITPet(root, split="trainval", transform=eval_transform(), download=True)
    test = datasets.OxfordIIITPet(root, split="test", transform=eval_transform(), download=True)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(full_train), generator=g).tolist()
    n_val = int(len(perm) * val_frac)
    train, val = Subset(full_train, perm[n_val:]), Subset(full_val, perm[:n_val])

    def loader(ds, shuffle):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True)

    return loader(train, True), loader(val, False), loader(test, False), full_train.classes
