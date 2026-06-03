#!/usr/bin/env python3
"""
Evaluation script: load trained checkpoint, run on test set, generate report.

Outputs:
- Overall accuracy, per-class accuracy
- Confusion matrix plot
- Classification report

Usage:
    python eval.py --checkpoint checkpoints/best.pt --data data/
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns  # TODO: maybe remove this dependency, just use imshow
from sklearn.metrics import classification_report, confusion_matrix

from train import build_model, load_data


def load_checkpoint(checkpoint_path, device):
    """Load model from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = build_model(num_classes=10)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_all(model, loader, device):
    """Get predictions for entire dataset."""
    all_preds = []
    all_targets = []

    for data, target in loader:
        data = data.to(device).float()
        output = model(data)
        preds = output.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(target.numpy())

    return np.concatenate(all_preds), np.concatenate(all_targets)


def plot_confusion_matrix(y_true, y_pred, class_names, output_path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"[+] Saved confusion matrix to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/")
    parser.add_argument("--output", default="eval_results/")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using: {device}")

    # load data
    # need test data — use val split for now since we don't have a test split
    # TODO: add proper test set loading
    train_ds, val_ds = load_data(args.data)
    from torch.utils.data import DataLoader
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=2)

    # load class names
    class_names = [f"class_{i}" for i in range(10)]
    classes_file = os.path.join(args.data, "classes.txt")
    if os.path.exists(classes_file):
        with open(classes_file) as f:
            class_names = [l.strip() for l in f.readlines()]

    # load model
    model = load_checkpoint(args.checkpoint, device)
    print(f"Loaded checkpoint: {args.checkpoint}")

    # evaluate
    preds, targets = predict_all(model, val_loader, device)
    accuracy = 100.0 * (preds == targets).mean()
    print(f"\nAccuracy: {accuracy:.2f}%")

    # classification report
    report = classification_report(targets, preds, target_names=class_names)
    print("\n" + report)

    os.makedirs(args.output, exist_ok=True)

    # save report
    with open(os.path.join(args.output, "report.txt"), "w") as f:
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Accuracy: {accuracy:.2f}%\n\n")
        f.write(report)

    # confusion matrix
    plot_confusion_matrix(targets, preds, class_names,
                         os.path.join(args.output, "confusion_matrix.png"))

    print(f"\n[+] Results saved to {args.output}/")


if __name__ == "__main__":
    main()
