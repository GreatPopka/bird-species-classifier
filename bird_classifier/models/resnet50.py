from __future__ import annotations

from dataclasses import dataclass

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import MulticlassAccuracy
from torchvision.models import ResNet50_Weights, resnet50


@dataclass(frozen=True)
class ResNet50Config:
    pretrained: bool = True
    freeze_backbone_epochs: int = 1


class LitResNet50(pl.LightningModule):
    def __init__(self, num_classes: int, lr: float, cfg: ResNet50Config):
        super().__init__()
        self.save_hyperparameters(ignore=["cfg"])
        self.cfg = cfg

        weights = ResNet50_Weights.DEFAULT if bool(cfg.pretrained) else None
        self.backbone = resnet50(weights=weights)
        in_features = int(self.backbone.fc.in_features)
        self.backbone.fc = nn.Linear(in_features, int(num_classes))

        self.train_acc = MulticlassAccuracy(num_classes=int(num_classes))
        self.val_acc = MulticlassAccuracy(num_classes=int(num_classes))

        self._freeze_backbone()

    def _freeze_backbone(self) -> None:
        for name, p in self.backbone.named_parameters():
            if name.startswith("fc."):
                p.requires_grad = True
            else:
                p.requires_grad = False

    def _unfreeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True

    def on_train_epoch_start(self) -> None:
        if int(self.current_epoch) >= int(self.cfg.freeze_backbone_epochs):
            self._unfreeze_backbone()

    def forward(self, x):
        return self.backbone(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        acc = self.train_acc(logits, y)
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        acc = self.val_acc(logits, y)
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=float(self.hparams.lr))
