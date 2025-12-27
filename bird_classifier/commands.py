from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field

import mlflow
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf


@dataclass
class MlflowConfig:
    tracking_uri: str = "http://127.0.0.1:8080"
    experiment: str = "bird-species-classifier"


@dataclass
class TrainConfig:
    seed: int = 42
    max_epochs: int = 1
    batch_size: int = 64
    lr: float = 1e-3
    num_classes: int = 200
    image_size: int = 224
    fast_dev_run: bool = True
    use_mlflow: bool = False
    mlflow: MlflowConfig = field(default_factory=MlflowConfig)


cs = ConfigStore.instance()
cs.store(name="train_config", node=TrainConfig)


class LitToyClassifier(pl.LightningModule):
    def __init__(self, num_classes: int, lr: float):
        super().__init__()
        self.save_hyperparameters()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 224 * 224, 512),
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
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)


class ToyDataModule(pl.LightningDataModule):
    def __init__(self, batch_size: int, num_classes: int, image_size: int):
        super().__init__()
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.image_size = image_size

    def setup(self, stage=None):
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
            self.train_ds, batch_size=self.batch_size, shuffle=True
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(self.val_ds, batch_size=self.batch_size)


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def train() -> None:
    cfg = OmegaConf.structured(TrainConfig())
    cfg = OmegaConf.to_object(cfg)

    pl.seed_everything(cfg.seed, workers=True)

    model = LitToyClassifier(num_classes=cfg.num_classes, lr=cfg.lr)
    data = ToyDataModule(
        batch_size=cfg.batch_size,
        num_classes=cfg.num_classes,
        image_size=cfg.image_size,
    )

    trainer = pl.Trainer(
        max_epochs=cfg.max_epochs,
        fast_dev_run=cfg.fast_dev_run,
        log_every_n_steps=1,
        enable_checkpointing=False,
        enable_progress_bar=True,
    )

    if cfg.use_mlflow:
        mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
        mlflow.set_experiment(cfg.mlflow.experiment)
        os.environ["MLFLOW_TRACKING_URI"] = cfg.mlflow.tracking_uri
        with mlflow.start_run():
            mlflow.log_params(
                {
                    "seed": cfg.seed,
                    "max_epochs": cfg.max_epochs,
                    "batch_size": cfg.batch_size,
                    "lr": cfg.lr,
                    "num_classes": cfg.num_classes,
                    "image_size": cfg.image_size,
                    "fast_dev_run": cfg.fast_dev_run,
                    "git_commit": _git_commit(),
                }
            )
            trainer.fit(model, datamodule=data)
    else:
        trainer.fit(model, datamodule=data)


if __name__ == "__main__":
    train()
