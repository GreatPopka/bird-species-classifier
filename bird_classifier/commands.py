from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import mlflow
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint

from bird_classifier.data.cub import CubDataConfig, CubDataModule
from bird_classifier.models.resnet50 import LitResNet50, ResNet50Config


@dataclass
class MlflowConfig:
    tracking_uri: str
    experiment: str


def _git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


class LitToyClassifier(pl.LightningModule):
    def __init__(self, num_classes: int, lr: float, image_size: int):
        super().__init__()
        self.save_hyperparameters()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * image_size * image_size, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes),
        )

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self.model(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self.model(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=float(self.hparams.lr))


class ToyDataModule(pl.LightningDataModule):
    def __init__(self, batch_size: int, num_classes: int, image_size: int):
        super().__init__()
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.image_size = image_size

    def setup(self, stage: str | None = None):
        g = torch.Generator().manual_seed(123)
        n_train = 512
        n_val = 256
        x_train = torch.rand(n_train, 3, self.image_size, self.image_size, generator=g)
        y_train = torch.randint(0, self.num_classes, (n_train,), generator=g)
        x_val = torch.rand(n_val, 3, self.image_size, self.image_size, generator=g)
        y_val = torch.randint(0, self.num_classes, (n_val,), generator=g)
        self.train_ds = torch.utils.data.TensorDataset(x_train, y_train)
        self.val_ds = torch.utils.data.TensorDataset(x_val, y_val)

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_ds, batch_size=int(self.batch_size), shuffle=True
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(self.val_ds, batch_size=int(self.batch_size))


def _build_model(cfg: DictConfig) -> pl.LightningModule:
    model_name = str(cfg.model.name)

    if model_name == "toy":
        return LitToyClassifier(
            num_classes=int(cfg.train.num_classes),
            lr=float(cfg.train.lr),
            image_size=int(cfg.train.image_size),
        )

    if model_name == "resnet50":
        resnet_cfg = ResNet50Config(
            pretrained=bool(cfg.model.pretrained),
            freeze_backbone_epochs=int(cfg.model.freeze_backbone_epochs),
        )
        return LitResNet50(
            num_classes=int(cfg.train.num_classes),
            lr=float(cfg.train.lr),
            cfg=resnet_cfg,
        )

    raise ValueError(f"Unknown model: {model_name}")


def _build_data(cfg: DictConfig) -> pl.LightningDataModule:
    data_name = str(cfg.data.name)

    if data_name == "toy":
        return ToyDataModule(
            batch_size=int(cfg.train.batch_size),
            num_classes=int(cfg.train.num_classes),
            image_size=int(cfg.train.image_size),
        )

    if data_name == "cub":
        cub_cfg = CubDataConfig(
            root_dir=str(cfg.data.root_dir),
            val_ratio=float(getattr(cfg.data, "val_ratio", 0.1)),
            seed=int(cfg.train.seed),
            num_workers=int(cfg.data.num_workers),
        )
        return CubDataModule(
            cfg=cub_cfg,
            batch_size=int(cfg.train.batch_size),
            image_size=int(cfg.train.image_size),
        )

    raise ValueError(f"Unknown data: {data_name}")


def _resolve_config_dir() -> str:
    candidates = [
        Path.cwd() / "configs",
        Path(__file__).resolve().parents[1] / "configs",
        Path(__file__).resolve().parents[2] / "configs",
    ]
    for path in candidates:
        if path.is_dir():
            return str(path)
    raise FileNotFoundError("configs directory not found")


def train(cfg: DictConfig) -> None:
    pl.seed_everything(int(cfg.train.seed), workers=True)

    model = _build_model(cfg)
    data = _build_data(cfg)

    callbacks = []
    if bool(cfg.train.enable_checkpointing):
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(cfg.train.checkpoint_dir),
                monitor=str(cfg.train.checkpoint_monitor),
                mode=str(cfg.train.checkpoint_mode),
                save_top_k=int(cfg.train.save_top_k),
                save_last=bool(cfg.train.save_last),
            )
        )

    trainer = pl.Trainer(
        max_epochs=int(cfg.train.max_epochs),
        fast_dev_run=bool(cfg.train.fast_dev_run),
        log_every_n_steps=1,
        enable_checkpointing=bool(cfg.train.enable_checkpointing),
        enable_progress_bar=True,
        callbacks=callbacks,
    )

    params = {
        "seed": int(cfg.train.seed),
        "max_epochs": int(cfg.train.max_epochs),
        "batch_size": int(cfg.train.batch_size),
        "lr": float(cfg.train.lr),
        "num_classes": int(cfg.train.num_classes),
        "image_size": int(cfg.train.image_size),
        "fast_dev_run": bool(cfg.train.fast_dev_run),
        "model": str(cfg.model.name),
        "data": str(cfg.data.name),
        "git_commit": _git_commit(),
    }

    if bool(cfg.train.use_mlflow):
        mlflow_cfg = MlflowConfig(
            tracking_uri=str(cfg.logging.mlflow.tracking_uri),
            experiment=str(cfg.logging.mlflow.experiment),
        )
        mlflow.set_tracking_uri(mlflow_cfg.tracking_uri)
        mlflow.set_experiment(mlflow_cfg.experiment)
        os.environ["MLFLOW_TRACKING_URI"] = mlflow_cfg.tracking_uri
        with mlflow.start_run():
            mlflow.log_params(params)
            trainer.fit(model, datamodule=data)
    else:
        trainer.fit(model, datamodule=data)


def main() -> None:
    args = sys.argv[1:]
    print_cfg = None

    if "--cfg" in args:
        idx = args.index("--cfg")
        if idx + 1 < len(args):
            print_cfg = args[idx + 1]
            del args[idx : idx + 2]
        else:
            del args[idx : idx + 1]
            print_cfg = "job"

    config_dir = _resolve_config_dir()
    GlobalHydra.instance().clear()

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name="config", overrides=args)

    if print_cfg is not None:
        print(OmegaConf.to_yaml(cfg))
        return

    train(cfg)


if __name__ == "__main__":
    main()
