"""
Training loop for BraTS 3D U-Net
=================================
Usage:
    python train.py --data_root /path/to/brats2020 --epochs 200 --batch_size 1
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler
from torch.amp import autocast

from dataset import get_dataloaders
from losses import BCEDiceLoss, dice_metric, REGION_NAMES
from model import UNet3D


# ─────────────────────────────────────────────
#  Training epoch
# ─────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss = 0.0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)   # (B,4,H,W,D)
        labels = batch["label"].to(device, non_blocking=True)   # (B,3,H,W,D)

        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda"):
            logits = model(images)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)


# ─────────────────────────────────────────────
#  Validation epoch
# ─────────────────────────────────────────────

@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_dice = torch.zeros(3)

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with autocast():
            logits = model(images)
            loss   = criterion(logits, labels)

        total_loss += loss.item()
        total_dice += dice_metric(logits, labels).cpu()

    n = len(loader)
    return total_loss / n, total_dice / n


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def main(args):
    # ── Setup ──────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "training_log.json"

    # ── Data ───────────────────────────────────
    train_loader, val_loader = get_dataloaders(
        data_root    = args.data_root,
        val_fraction = args.val_fraction,
        batch_size   = args.batch_size,
        roi_size     = tuple(args.roi_size),
        num_workers  = args.num_workers,
    )
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # ── Model ──────────────────────────────────
    model = UNet3D(
        in_channels  = args.in_channels,
        out_channels = 3,
        base_features= args.base_features,
        depth        = args.depth,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")

    # ── Optimiser + scheduler ──────────────────
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    scaler    = GradScaler(enabled=device.type == "cuda")

    # ── Resume from checkpoint ─────────────────
    start_epoch   = 0
    best_val_dice = 0.0

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch   = ckpt["epoch"] + 1
        best_val_dice = ckpt.get("best_val_dice", 0.0)
        print(f"Resumed from epoch {start_epoch}")

    # ── Training loop ──────────────────────────
    log = []

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, scaler, device
        )
        val_loss, val_dices = val_epoch(model, val_loader, criterion, device)
        scheduler.step()

        mean_dice = val_dices.mean().item()
        elapsed   = time.time() - t0

        dice_str = " | ".join(
            f"{name}: {d:.4f}"
            for name, d in zip(REGION_NAMES, val_dices.tolist())
        )
        print(
            f"Epoch {epoch+1:03d}/{args.epochs} | "
            f"Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f} | "
            f"Dice — {dice_str} | Mean: {mean_dice:.4f} | {elapsed:.1f}s"
        )

        # ── Log ────────────────────────────────
        log.append({
            "epoch"      : epoch + 1,
            "train_loss" : train_loss,
            "val_loss"   : val_loss,
            "dice_WT"    : val_dices[0].item(),
            "dice_TC"    : val_dices[1].item(),
            "dice_ET"    : val_dices[2].item(),
            "mean_dice"  : mean_dice,
        })
        with open(log_path, "w") as f:
            json.dump(log, f, indent=2)

        # ── Save best checkpoint ────────────────
        if mean_dice > best_val_dice:
            best_val_dice = mean_dice
            torch.save(
                {
                    "epoch"         : epoch,
                    "model"         : model.state_dict(),
                    "optimizer"     : optimizer.state_dict(),
                    "scheduler"     : scheduler.state_dict(),
                    "best_val_dice" : best_val_dice,
                    "args"          : vars(args),
                },
                out_dir / "best_model.pt",
            )
            print(f"  ✓ Saved best model (mean Dice {best_val_dice:.4f})")

        # ── Save latest checkpoint every N epochs ──
        if (epoch + 1) % args.save_every == 0:
            torch.save(
                {
                    "epoch"         : epoch,
                    "model"         : model.state_dict(),
                    "optimizer"     : optimizer.state_dict(),
                    "scheduler"     : scheduler.state_dict(),
                    "best_val_dice" : best_val_dice,
                    "args"          : vars(args),
                },
                out_dir / f"checkpoint_epoch{epoch+1:03d}.pt",
            )

    print(f"\nTraining complete. Best mean Dice: {best_val_dice:.4f}")
    print(f"Checkpoints saved to: {out_dir}")


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BraTS 3D U-Net training")

    # Data
    parser.add_argument("--data_root",    required=True, help="Path to BraTS dataset root")
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--roi_size",     nargs=3, type=int, default=[128, 128, 128])
    parser.add_argument("--in_channels",  type=int, default=4)
    parser.add_argument("--num_workers",  type=int, default=4)

    # Model
    parser.add_argument("--base_features", type=int, default=32,
                        help="Feature channels at the first encoder level")
    parser.add_argument("--depth",         type=int, default=4,
                        help="Number of encoder/decoder levels")

    # Training
    parser.add_argument("--epochs",     type=int,   default=200)
    parser.add_argument("--batch_size", type=int,   default=1)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--save_every", type=int,   default=50,
                        help="Save periodic checkpoint every N epochs")

    # I/O
    parser.add_argument("--out_dir", default="./outputs", help="Output directory")
    parser.add_argument("--resume",  default=None,        help="Path to checkpoint to resume from")

    args = parser.parse_args()
    main(args)
