"""
src/losses/classification_loss.py
=================================
KL-grade classification loss + class-weight helpers for Task 1 (train-from-scratch).

Extracted verbatim from the former monolithic train_vim3d_classifier.py so the
training script becomes a thin orchestrator (mirrors the MAE_finetune layout).
Logic is unchanged.

Note on compute_class_weights: the original used isinstance(dataset, SyntheticMRIDataset)
to return uniform weights. This version checks for the presence of df/label_column
instead (SyntheticMRIDataset has neither) — behaviourally identical for both dataset
classes, and it avoids a fragile data->loss import.
"""

from __future__ import annotations

import argparse
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class FocalLoss(nn.Module):
    """Focal loss for class imbalance in KL grading."""

    def __init__(self, gamma: float = 1.2, weight: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.gamma = gamma
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1.0 - pt) ** self.gamma) * log_pt
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return loss.mean()


def compute_class_weights(dataset, num_classes: int, device: torch.device) -> torch.Tensor:
    """Inverse-frequency class weights from a labeled dataset.

    Synthetic / label-less datasets (no ``df``/``label_column``) get uniform weights —
    they are only used for smoke tests.
    """
    df = getattr(dataset, "df", None)
    label_column = getattr(dataset, "label_column", None)
    if df is None or label_column is None:
        # Synthetic smoke datasets cycle labels uniformly -> equal weights.
        return torch.ones(num_classes, dtype=torch.float32, device=device)
    labels = df[label_column].astype(int).to_numpy()
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    total = float(counts.sum())
    weights = np.zeros(num_classes, dtype=np.float32)
    nonzero = counts > 0
    weights[nonzero] = total / (num_classes * counts[nonzero])
    return torch.tensor(weights, dtype=torch.float32, device=device)


def build_criterion(args: argparse.Namespace, class_weights: Optional[torch.Tensor]) -> nn.Module:
    if args.loss == "ce":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    return FocalLoss(gamma=args.focal_gamma, weight=class_weights)
