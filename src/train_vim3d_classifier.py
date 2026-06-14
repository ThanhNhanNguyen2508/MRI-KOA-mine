"""
src/train_vim3d_classifier.py
==============================
Task 1 - Train VisionMamba3DClassifier from scratch for KL grading (grades 0-4).

Thin orchestrator: parse CLI -> build loaders/model/criterion/optimizer/scheduler
-> call the training engine. Loss lives in src/losses/classification_loss.py and
the training engine in src/engine/train_engine.py (mirrors the MAE_finetune layout).
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.mri_dataset import MRINumpyDataset, SyntheticMRIDataset
from src.models.vim3d_classifier import build_vim3d_classifier
from src.losses.classification_loss import build_criterion, compute_class_weights
from src.engine.train_engine import (
    make_grad_scaler,
    make_optimizer,
    make_scheduler,
    count_trainable_parameters,
    train_one_epoch,
    evaluate,
    append_log,
    save_json,
    save_checkpoint,
)


# Argument parser
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task 1: Train VisionMamba3D from scratch for KL grading."
    )
    # -- Paths
    # Default matches the real workspace layout (run from Train-from-scratch/).
    parser.add_argument("--data-root", type=Path,
                        default=Path("..") / ".." / "SAG_3D_DESS_v1")
    parser.add_argument("--train-csv", type=str, default="train.csv")
    parser.add_argument("--val-csv", type=str, default="validation.csv")
    parser.add_argument("--test-csv", type=str, default="test.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("output/vim3d_scratch"))

    # -- Model architecture
    parser.add_argument("--volume-size", type=int, nargs=3, default=[120, 160, 160])
    parser.add_argument("--patch-size", type=int, nargs=3, default=[12, 16, 16])
    parser.add_argument("--encoder-dim", type=int, default=192,
                        help="Hidden dim of ViM encoder (Tiny=192, Small=384).")
    parser.add_argument("--encoder-depth", type=int, default=12,
                        help="Number of BidirVimBlock layers.")
    parser.add_argument("--head-dropout", type=float, default=0.2)
    parser.add_argument("--drop-path-rate", type=float, default=0.1,
                        help="Stochastic depth max rate (increases linearly with depth).")
    parser.add_argument("--pool", choices=["mean", "max"], default="mean")
    parser.add_argument("--num-classes", type=int, default=5)
    parser.add_argument("--mamba-backend",
                        choices=["auto", "mamba_ssm", "fallback"], default="auto")

    # -- Training schedule
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--encoder-lr", type=float, default=3e-4,
                        help="LR for encoder. Scratch training needs higher LR than fine-tuning (1e-5).")
    parser.add_argument("--head-lr", type=float, default=1e-3,
                        help="LR for classification head (3-10x higher than encoder LR).")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--clip-grad", type=float, default=1.0)

    # -- Loss
    parser.add_argument("--loss", choices=["focal", "ce"], default="focal")
    parser.add_argument("--focal-gamma", type=float, default=1.2)
    parser.add_argument("--class-weights", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--label-smoothing", type=float, default=0.0)

    # -- Data
    parser.add_argument("--normalization",
                        choices=["none", "minmax", "zscore", "percentile"], default="minmax")
    parser.add_argument("--augment", choices=["none", "light"], default="light")
    parser.add_argument("--limit-samples", type=int, default=None)

    # -- Misc
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=0,
                        help="Save epoch_NNNN.pt every N epochs. 0 = best/latest only.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build model + loaders + one forward pass, then exit.")

    # -- Debug / Synthetic
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic random data instead of real CSV/NPZ files. "
                             "Implies --allow-debug-fallback. "
                             "For smoke/shape checks ONLY - no scientific validity.")
    parser.add_argument("--allow-debug-fallback", action="store_true",
                        help="Allow DebugFallbackBidirSSM (Conv1d) when mamba_ssm is "
                             "unavailable. ONLY for debug/smoke checks. "
                             "Results are NOT valid for real experiments.")
    return parser.parse_args()


# Helpers
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


# Loader
def build_loader(
    args: argparse.Namespace,
    split_csv: str,
    *,
    batch_size: int,
    shuffle: bool,
    augment: str,
    target_shape: Iterable[int],
    device: torch.device,
) -> DataLoader:
    if getattr(args, "synthetic", False):
        n_samples = args.limit_samples or 16
        dataset = SyntheticMRIDataset(
            num_samples=n_samples,
            volume_size=tuple(target_shape),
            num_classes=args.num_classes,
            seed=args.seed,
        )
    else:
        dataset = MRINumpyDataset(
            data_root=args.data_root,
            split_csv=split_csv,
            target_shape=target_shape,
            normalization=args.normalization,
            augment=augment,
            return_label=True,
            limit_samples=args.limit_samples,
        )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    # num_workers=0 is safest for synthetic on Windows (no shared memory needed)
    nw = 0 if getattr(args, "synthetic", False) else args.num_workers
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=nw,
        pin_memory=device.type == "cuda",
        persistent_workers=args.persistent_workers and nw > 0,
        prefetch_factor=args.prefetch_factor if nw > 0 else None,
        worker_init_fn=seed_worker if nw > 0 else None,
        generator=generator if shuffle else None,
        drop_last=False,
    )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    args = parse_args()
    print("Starting Task 1: VisionMamba3D - Train from Scratch", flush=True)
    print(f"Output dir: {args.output_dir}", flush=True)

    # Derive debug-fallback flag: --synthetic always implies allow_debug_fallback.
    allow_debug_fallback: bool = args.allow_debug_fallback or args.synthetic
    if args.synthetic:
        print(
            "WARNING: --synthetic mode: using random data. "
            "Debug fallback backend is allowed. "
            "Results have NO scientific validity.",
            flush=True,
        )
    elif allow_debug_fallback:
        print(
            "WARNING: --allow-debug-fallback is set. "
            "DebugFallbackBidirSSM may be used if mamba_ssm is unavailable. "
            "Do NOT use results for real experiments.",
            flush=True,
        )

    set_seed(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Build model_config
    model_config = {
        "volume_size": tuple(args.volume_size),
        "patch_size": tuple(args.patch_size),
        "encoder_dim": args.encoder_dim,
        "encoder_depth": args.encoder_depth,
        "drop_path_rate": args.drop_path_rate,
        "mamba_backend": args.mamba_backend,
    }

    #  Loaders (3 splits)
    train_loader = build_loader(
        args, args.train_csv, batch_size=args.batch_size, shuffle=True,
        augment=args.augment, target_shape=model_config["volume_size"], device=device,
    )
    val_loader = build_loader(
        args, args.val_csv, batch_size=args.batch_size, shuffle=False,
        augment="none", target_shape=model_config["volume_size"], device=device,
    )
    test_loader = build_loader(
        args, args.test_csv, batch_size=args.batch_size, shuffle=False,
        augment="none", target_shape=model_config["volume_size"], device=device,
    )

    #  Model (random init - no pretrained weights)
    #  allow_debug_fallback controls whether DebugFallbackBidirSSM is permitted.
    #  With the default (False), the model raises RuntimeError if mamba_ssm is absent.
    model = build_vim3d_classifier(
        volume_size=model_config["volume_size"],
        patch_size=model_config["patch_size"],
        encoder_dim=model_config["encoder_dim"],
        encoder_depth=model_config["encoder_depth"],
        head_dropout=args.head_dropout,
        drop_path_rate=model_config["drop_path_rate"],
        mamba_backend=model_config["mamba_backend"],
        allow_debug_fallback=allow_debug_fallback,
        pool=args.pool,
        num_classes=args.num_classes,
    ).to(device)

    #  Loss / Optimizer / Scheduler
    class_weights = None
    if args.class_weights == "balanced":
        class_weights = compute_class_weights(train_loader.dataset, args.num_classes, device)

    criterion = build_criterion(args, class_weights).to(device)
    optimizer = make_optimizer(args, model)
    updates_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum_steps))
    scheduler = make_scheduler(args, optimizer, updates_per_epoch)
    scaler = make_grad_scaler(device, args.amp)

    #  Save setup info
    save_json(args.output_dir / "args.json", vars(args))
    save_json(args.output_dir / "vim3d_setup.json", {
        "model_config": model_config,
        "encoder_backend": model.encoder_backend,
        "num_patches": model.num_patches,
        "grid_size": list(model.grid_size),
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "test_samples": len(test_loader.dataset),
        "class_weights": class_weights.detach().cpu().tolist() if class_weights is not None else None,
    })

    #  Print summary
    trainable, total = count_trainable_parameters(model)
    print(f"Device       : {device}")
    print(f"Volume/Patch : {model_config['volume_size']} / {model_config['patch_size']}")
    print(f"Grid size    : {model.grid_size}  ->  {model.num_patches} tokens")
    print(f"Encoder      : ViM dim={model_config['encoder_dim']} depth={model_config['encoder_depth']}")
    print(f"SSM backend  : {model.encoder_backend}")
    print(f"Params       : trainable {trainable/1e6:.2f}M / total {total/1e6:.2f}M")
    print(f"Train/Val/Test samples: {len(train_loader.dataset)}/{len(val_loader.dataset)}/{len(test_loader.dataset)}")
    if class_weights is not None:
        print(f"Class weights: {[round(x, 4) for x in class_weights.detach().cpu().tolist()]}")

    if args.dry_run:
        # One forward pass to verify input/output shapes end-to-end.
        print("Running one forward pass to verify pipeline shapes...", flush=True)
        model.eval()
        with torch.no_grad():
            sample_vol, sample_lbl = next(iter(train_loader))
            sample_vol = sample_vol[:1].to(device)
            logits = model(sample_vol)
            print(
                f"  input  : {tuple(sample_vol.shape)}\n"
                f"  logits : {tuple(logits.shape)}\n"
                f"  backend: {model.encoder_backend}",
                flush=True,
            )
        print("Dry run completed successfully. No training was started.", flush=True)
        return

    #  Training loop
    log_path = args.output_dir / "vim3d_log.csv"
    best_score = float("-inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        train_loss, train_acc, global_step = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler,
            device, args, epoch, global_step,
        )
        val_metrics = evaluate(
            model, val_loader, criterion, device, args.amp, args.num_classes,
            desc="validation",
        )
        elapsed = time.time() - epoch_start
        score = float(val_metrics["macro_f1"])   # selection criterion for best checkpoint

        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "val_quadratic_kappa": val_metrics["quadratic_kappa"],
            "encoder_lr": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[1]["lr"],
            "seconds": elapsed,
            "global_step": global_step,
        }
        append_log(log_path, metrics)
        save_json(args.output_dir / "val_metrics_latest.json", val_metrics)

        # Save latest checkpoint every epoch.
        save_checkpoint(
            args.output_dir / "latest.pt",
            model, optimizer, scheduler, scaler, args, epoch, metrics,
            model_config, max(best_score, score), global_step,
        )

        # Save best checkpoint when score improves.
        if score > best_score:
            best_score = score
            save_checkpoint(
                args.output_dir / "best.pt",
                model, optimizer, scheduler, scaler, args, epoch, metrics,
                model_config, best_score, global_step,
            )
            save_json(args.output_dir / "val_metrics_best.json", val_metrics)

        # Periodic snapshot every save_every epochs.
        if args.save_every > 0 and epoch % args.save_every == 0:
            save_checkpoint(
                args.output_dir / f"epoch_{epoch:04d}.pt",
                model, optimizer, scheduler, scaler, args, epoch, metrics,
                model_config, best_score, global_step,
            )

        print(
            f"Epoch {epoch:03d}: train_loss={train_loss:.5f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_metrics['loss']:.5f}, val_macro_f1={val_metrics['macro_f1']:.4f}, "
            f"val_kappa={val_metrics['quadratic_kappa']:.4f}, time={elapsed:.1f}s"
        )

    #  Final test on best checkpoint
    best_path = args.output_dir / "best.pt"
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        print(f"\nLoaded best checkpoint from epoch {ckpt['epoch']} (val_macro_f1={ckpt['best_score']:.4f})")

    test_metrics = evaluate(
        model, test_loader, criterion, device, args.amp, args.num_classes, desc="test",
    )
    save_json(args.output_dir / "test_metrics.json", test_metrics)

    print(
        "\nTest results: "
        f"loss={test_metrics['loss']:.5f}, "
        f"acc={test_metrics['accuracy']:.4f}, "
        f"macro_f1={test_metrics['macro_f1']:.4f}, "
        f"balanced_acc={test_metrics['balanced_accuracy']:.4f}, "
        f"kappa={test_metrics['quadratic_kappa']:.4f}"
    )


if __name__ == "__main__":
    main()
