"""
src/engine/train_engine.py
==========================
Training engine for Task 1 (VisionMamba3D train-from-scratch KL classifier).

Extracted verbatim from the former monolithic train_vim3d_classifier.py so the
training script becomes a thin orchestrator (mirrors the MAE_finetune layout).
Logic is unchanged: AMP helpers, 2-group AdamW + OneCycleLR, train/eval loops,
full metric suite, CSV/JSON/checkpoint I/O.
"""

from __future__ import annotations

import argparse
import csv
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


# ---------------------------------------------------------------------------
# AMP helpers (unified torch.amp with legacy fallback)
# ---------------------------------------------------------------------------

def amp_context(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda")
    return torch.cuda.amp.autocast()


def make_grad_scaler(device: torch.device, enabled: bool):
    enabled = enabled and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


# ---------------------------------------------------------------------------
# Optimizer + Scheduler + param counting
# ---------------------------------------------------------------------------

def make_optimizer(args: argparse.Namespace, model: nn.Module) -> torch.optim.Optimizer:
    """AdamW with two param groups: encoder (low LR) and head (high LR)."""
    return torch.optim.AdamW(
        [
            {"params": list(model.encoder_parameters()), "lr": args.encoder_lr, "name": "encoder"},
            {"params": list(model.head_parameters()),    "lr": args.head_lr,    "name": "head"},
        ],
        weight_decay=args.weight_decay,
    )


def make_scheduler(args: argparse.Namespace, optimizer: torch.optim.Optimizer, steps_per_epoch: int):
    """OneCycleLR scheduler (matches stage2 classifier settings)."""
    total_steps = max(1, steps_per_epoch * args.epochs)
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[args.encoder_lr, args.head_lr],
        total_steps=total_steps,
        pct_start=0.1,
        div_factor=10.0,
        final_div_factor=100.0,
    )


def count_trainable_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


# ---------------------------------------------------------------------------
# Train / Eval loops
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    device: torch.device,
    args: argparse.Namespace,
    epoch: int,
    global_step: int,
) -> Tuple[float, float, int]:
    model.train()
    running_loss = 0.0
    correct = 0
    seen = 0
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} train")
    for batch_idx, (volume, label) in enumerate(pbar):
        volume = volume.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True).long()

        with amp_context(device, args.amp):
            logits = model(volume)
            loss = criterion(logits, label) / args.grad_accum_steps

        scaler.scale(loss).backward()

        # Step optimizer every grad_accum_steps batches.
        should_step = (batch_idx + 1) % args.grad_accum_steps == 0 or (batch_idx + 1) == len(loader)
        if should_step:
            if args.clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scale_before = scaler.get_scale() if scaler.is_enabled() else None
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            # Only step scheduler when optimizer actually updated (skip on AMP overflow).
            if scale_before is None or scaler.get_scale() >= scale_before:
                scheduler.step()
            global_step += 1

        batch_loss = float(loss.detach().item() * args.grad_accum_steps)
        running_loss += batch_loss * volume.size(0)
        pred = logits.detach().argmax(dim=1)
        correct += int((pred == label).sum().item())
        seen += int(label.numel())
        pbar.set_postfix({
            "loss": f"{batch_loss:.4f}",
            "acc": f"{correct / max(1, seen):.4f}",
            "lr": f"{optimizer.param_groups[-1]['lr']:.2e}",
        })

    return running_loss / len(loader.dataset), correct / max(1, seen), global_step


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp: bool,
    num_classes: int,
    desc: str,
) -> Dict:
    """Evaluate and compute metrics for a given split."""
    model.eval()
    running_loss = 0.0
    all_labels, all_preds, all_probs = [], [], []

    for volume, label in tqdm(loader, desc=desc):
        volume = volume.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True).long()
        with amp_context(device, amp):
            logits = model(volume)
            loss = criterion(logits, label)
        probs = torch.softmax(logits.detach().float(), dim=1)
        running_loss += float(loss.detach().item()) * volume.size(0)
        all_labels.append(label.detach().cpu().numpy())
        all_preds.append(probs.argmax(dim=1).cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    labels = np.concatenate(all_labels)
    preds = np.concatenate(all_preds)
    probs = np.concatenate(all_probs)
    metrics = {
        "loss": running_loss / len(loader.dataset),
        "accuracy": accuracy_score(labels, preds),
        "balanced_accuracy": balanced_accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0),
        "quadratic_kappa": cohen_kappa_score(labels, preds, weights="quadratic"),
        "confusion_matrix": confusion_matrix(labels, preds, labels=list(range(num_classes))).tolist(),
        "classification_report": classification_report(
            labels, preds, labels=list(range(num_classes)),
            target_names=[f"KL_{idx}" for idx in range(num_classes)],
            output_dict=True, zero_division=0,
        ),
    }
    try:
        one_hot = np.eye(num_classes, dtype=np.float32)[labels]
        metrics["macro_roc_auc_ovr"] = roc_auc_score(one_hot, probs, average="macro", multi_class="ovr")
    except ValueError:
        metrics["macro_roc_auc_ovr"] = None
    return metrics


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def append_log(log_path: Path, row: Dict) -> None:
    write_header = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_json(path: Path, payload: Dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
    tmp_path.replace(path)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    args: argparse.Namespace,
    epoch: int,
    metrics: Dict,
    model_config: Dict,
    best_score: float,
    global_step: int,
) -> None:
    payload = {
        "epoch": epoch,
        "metrics": metrics,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "args": vars(args),
        "model_config": model_config,
        "best_score": best_score,
        "global_step": global_step,
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
