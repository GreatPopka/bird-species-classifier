from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


@dataclass(frozen=True)
class CubDataConfig:
    root_dir: str
    val_ratio: float = 0.1
    seed: int = 42
    num_workers: int = 2


def _read_mapping_file(path: Path) -> dict[int, str]:
    mapping: dict[int, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            left, right = line.strip().split()
            mapping[int(left)] = right
    return mapping


def _read_label_file(path: Path) -> dict[int, int]:
    mapping: dict[int, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            left, right = line.strip().split()
            mapping[int(left)] = int(right)
    return mapping


def _read_split_file(path: Path) -> dict[int, int]:
    mapping: dict[int, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            left, right = line.strip().split()
            mapping[int(left)] = int(right)
    return mapping


class CubDataset(Dataset):
    def __init__(self, root_dir: Path, image_ids: list[int], transform):
        self.root_dir = root_dir
        self.image_ids = image_ids
        self.transform = transform

        images_txt = root_dir / "images.txt"
        labels_txt = root_dir / "image_class_labels.txt"

        if not images_txt.exists():
            raise FileNotFoundError(f"Missing file: {images_txt}")
        if not labels_txt.exists():
            raise FileNotFoundError(f"Missing file: {labels_txt}")

        self.id_to_relpath = _read_mapping_file(images_txt)
        self.id_to_label = _read_label_file(labels_txt)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        image_id = self.image_ids[idx]
        rel_path = self.id_to_relpath[image_id]
        label_1_based = self.id_to_label[image_id]
        label = int(label_1_based) - 1

        image_path = self.root_dir / "images" / rel_path
        if not image_path.exists():
            raise FileNotFoundError(f"Missing image: {image_path}")

        image = Image.open(image_path).convert("RGB")
        x = self.transform(image)
        y = torch.tensor(label, dtype=torch.long)
        return x, y


class CubDataModule(LightningDataModule):
    def __init__(self, cfg: CubDataConfig, batch_size: int, image_size: int):
        super().__init__()
        self.cfg = cfg
        self.batch_size = batch_size
        self.image_size = image_size

        self.root_dir = Path(cfg.root_dir)

        self.train_ids: list[int] = []
        self.val_ids: list[int] = []
        self.test_ids: list[int] = []

        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        self.train_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(self.image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

        self.eval_transform = transforms.Compose(
            [
                transforms.Resize(self.image_size + 32),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

        self.train_ds: CubDataset | None = None
        self.val_ds: CubDataset | None = None
        self.test_ds: CubDataset | None = None

    def prepare_data(self) -> None:
        required = [
            self.root_dir / "images",
            self.root_dir / "images.txt",
            self.root_dir / "image_class_labels.txt",
            self.root_dir / "train_test_split.txt",
        ]
        missing = [p for p in required if not p.exists()]
        if missing:
            missing_str = ", ".join(str(p) for p in missing)
            raise FileNotFoundError(
                f"CUB dataset not found or incomplete: {missing_str}"
            )

    def setup(self, stage: str | None = None) -> None:
        split_txt = self.root_dir / "train_test_split.txt"
        split_map = _read_split_file(split_txt)

        train_ids = [img_id for img_id, flag in split_map.items() if int(flag) == 1]
        test_ids = [img_id for img_id, flag in split_map.items() if int(flag) == 0]

        g = torch.Generator().manual_seed(int(self.cfg.seed))
        perm = torch.randperm(len(train_ids), generator=g).tolist()
        train_ids_shuffled = [train_ids[i] for i in perm]

        val_size = int(round(len(train_ids_shuffled) * float(self.cfg.val_ratio)))
        val_ids = train_ids_shuffled[:val_size]
        train_ids_final = train_ids_shuffled[val_size:]

        self.train_ids = train_ids_final
        self.val_ids = val_ids
        self.test_ids = test_ids

        self.train_ds = CubDataset(self.root_dir, self.train_ids, self.train_transform)
        self.val_ds = CubDataset(self.root_dir, self.val_ids, self.eval_transform)
        self.test_ds = CubDataset(self.root_dir, self.test_ids, self.eval_transform)

    def train_dataloader(self):
        if self.train_ds is None:
            raise RuntimeError("DataModule is not set up")
        return DataLoader(
            self.train_ds,
            batch_size=int(self.batch_size),
            shuffle=True,
            num_workers=int(self.cfg.num_workers),
            pin_memory=True,
        )

    def val_dataloader(self):
        if self.val_ds is None:
            raise RuntimeError("DataModule is not set up")
        return DataLoader(
            self.val_ds,
            batch_size=int(self.batch_size),
            shuffle=False,
            num_workers=int(self.cfg.num_workers),
            pin_memory=True,
        )

    def test_dataloader(self):
        if self.test_ds is None:
            raise RuntimeError("DataModule is not set up")
        return DataLoader(
            self.test_ds,
            batch_size=int(self.batch_size),
            shuffle=False,
            num_workers=int(self.cfg.num_workers),
            pin_memory=True,
        )
