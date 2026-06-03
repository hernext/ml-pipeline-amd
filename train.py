#!/usr/bin/env python3
"""
Training script optimized for AMD GPUs with ROCm.

Features:
- Mixed precision training (FP16) via torch.cuda.amp
- Multi-GPU via DataParallel or DistributedDataParallel
- Learning rate scheduling, gradient clipping
- Checkpoint saving/loading
- Basic logging to stdout (TODO: add wandb)

Usage:
    python train.py --data data/ --epochs 50 --batch-size 128
    python train.py --data data/ --epochs 50 --gpus 0,1,2,3 --lr 0.01

NOTE: PyTorch on ROCm uses torch.cuda namespace for AMD GPUs.
      Don't be confused by "cuda" in the API — it works on AMD too.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


def load_data(data_dir):
    """Load preprocessed numpy data."""
    train_data = np.load(os.path.join(data_dir, "train_data.npy"))
    train_labels = np.load(os.path.join(data_dir, "train_labels.npy"))
    val_data = np.load(os.path.join(data_dir, "val_data.npy"))
    val_labels = np.load(os.path.join(data_dir, "val_labels.npy"))

    # load normalization
    with open(os.path.join(data_dir, "normalization.json")) as f:
        norm = json.load(f)
    mean = np.array(norm["mean"]).reshape(1, 3, 1, 1)
    std = np.array(norm["std"]).reshape(1, 3, 1, 1)

    # normalize
    train_data = (train_data.astype(np.float32) / 255.0 - mean) / std
    val_data = (val_data.astype(np.float32) / 255.0 - mean) / std

    train_ds = TensorDataset(torch.from_numpy(train_data), torch.from_numpy(train_labels.astype(np.int64)))
    val_ds = TensorDataset(torch.from_numpy(val_data), torch.from_numpy(val_labels.astype(np.int64)))

    return train_ds, val_ds


def build_model(num_classes=10):
    """Simple CNN. Nothing fancy.
    
    TODO: switch to resnet18 or something actually useful for real experiments.
    This is just fast for testing the pipeline.
    """
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, num_classes)
    )
    return model


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch):
    """Single training epoch with optional mixed precision."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)
        data = data.float()  # sometimes numpy loading gives weird dtypes

        optimizer.zero_grad()

        # mixed precision forward
        with torch.cuda.amp.autocast():
            output = model(data)
            loss = criterion(output, target)

        scaler.scale(loss).backward()

        # gradient clipping — helps with AMD FP16 training stability
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)

        if batch_idx % 50 == 0:
            print(f"  [{epoch}] batch {batch_idx}/{len(loader)}: loss={loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    for data, target in loader:
        data, target = data.to(device), target.to(device)
        output = model(data.float())
        total_loss += criterion(output, target).item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)

    return total_loss / len(loader), 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser(description="Train on AMD GPU")
    parser.add_argument("--data", default="data/", help="Data directory")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU IDs")
    parser.add_argument("--checkpoint-dir", default="checkpoints/")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint")
    args = parser.parse_args()

    # device setup
    gpu_ids = [int(x) for x in args.gpus.split(",")]
    device = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        # helpful for AMD debugging
        print(f"ROCm/HIP visible devices: {os.environ.get('HIP_VISIBLE_DEVICES', 'all')}")

    # data
    print("Loading data...")
    train_ds, val_ds = load_data(args.data)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)

    # model
    model = build_model(num_classes=10)
    model = model.to(device)

    if len(gpu_ids) > 1:
        print(f"Using DataParallel on GPUs: {gpu_ids}")
        model = nn.DataParallel(model, device_ids=gpu_ids)

    # optimizer + scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler()  # mixed precision

    # resume?
    start_epoch = 0
    best_acc = 0.0
    if args.resume and os.path.exists(args.resume):
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        best_acc = ckpt.get("best_acc", 0.0)

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # training loop
    print(f"\nStarting training: {args.epochs} epochs, batch_size={args.batch_size}")
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, epoch)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        print(f"Epoch {epoch}/{args.epochs}: "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.1f}% "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.1f}% "
              f"lr={scheduler.get_last_lr()[0]:.6f} time={elapsed:.1f}s")

        # save checkpoint
        ckpt = {
            "epoch": epoch,
            "model_state": model.module.state_dict() if hasattr(model, "module") else model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_acc": best_acc,
        }
        torch.save(ckpt, os.path.join(args.checkpoint_dir, "last.pt"))

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(ckpt, os.path.join(args.checkpoint_dir, "best.pt"))
            print(f"  ** New best: {best_acc:.1f}%")

    print(f"\nTraining complete. Best val accuracy: {best_acc:.1f}%")


if __name__ == "__main__":
    main()
