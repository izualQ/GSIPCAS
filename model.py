# -*- coding: utf-8 -*-
"""Stage1: REFUEL vs STORE MLP on spatial features."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Stage1Config


class Stage1SpatialMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dims = [Stage1Config.INPUT_DIM, *Stage1Config.HIDDEN]
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU(), nn.Dropout(Stage1Config.DROPOUT)]
        self.encoder = nn.Sequential(*layers)
        self.cls = nn.Linear(dims[-1], Stage1Config.NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        logits = self.cls(h)
        return logits, F.softmax(logits, dim=-1)
