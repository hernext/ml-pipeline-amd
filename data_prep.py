#!/usr/bin/env python3
"""
Data preparation script for ML pipeline.
Downloads datasets, preprocesses, and creates train/val/test splits.

Supports: CIFAR-10, CIFAR-100, ImageNet (if you have it), custom datasets.

Usage:
    python data_prep.py --dataset cifar10 --output data/
    python data_prep.py --dataset custom --data-dir /path/to/images --output data/
"""

import argparse
import os
import pickle
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np


def download_cifar10(output_dir):
    """Download and extract CIFAR-10."""
    url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    tar_path = os.path.join(output_dir, "cifar-10-python.tar.gz")

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(tar_path):
        print(f"Downloading CIFAR-10 from {url}...")
        urllib.request.urlretrieve(url, tar_path)
    else:
        print("Already downloaded.")

    print("Extracting...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(output_dir)

    # parse into numpy arrays
    data_dir = os.path.join(output_dir, "cifar-10-batches-py")
    train_data = []
    train_labels = []

    for i in range(1, 6):
        batch_file = os.path.join(data_dir, f"data_batch_{i}")
        with open(batch_file, "rb") as f:
            batch = pickle.load(f, encoding="bytes")
        train_data.append(batch[b"data"])
        train_labels.extend(batch[b"labels"])

    train_data = np.concatenate(train_data).reshape(-1, 3, 32, 32)
    train_labels = np.array(train_labels)

    # test set
    test_file = os.path.join(data_dir, "test_batch")
    with open(test_file, "rb") as f:
        test_batch = pickle.load(f, encoding="bytes")
    test_data = test_batch[b"data"].reshape(-1, 3, 32, 32)
    test_labels = np.array(test_batch[b"labels"])

    # split train into train/val (90/10)
    n_val = len(train_data) // 10
    val_data = train_data[:n_val]
    val_labels = train_labels[:n_val]
    train_data = train_data[n_val:]
    train_labels = train_labels[n_val:]

    # save as numpy
    np.save(os.path.join(output_dir, "train_data.npy"), train_data)
    np.save(os.path.join(output_dir, "train_labels.npy"), train_labels)
    np.save(os.path.join(output_dir, "val_data.npy"), val_data)
    np.save(os.path.join(output_dir, "val_labels.npy"), val_labels)
    np.save(os.path.join(output_dir, "test_data.npy"), test_data)
    np.save(os.path.join(output_dir, "test_labels.npy"), test_labels)

    print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    print(f"Saved to {output_dir}/")

    # save class names
    meta_file = os.path.join(data_dir, "batches.meta")
    with open(meta_file, "rb") as f:
        meta = pickle.load(f, encoding="bytes")
    class_names = [n.decode("utf-8") for n in meta[b"label_names"]]
    with open(os.path.join(output_dir, "classes.txt"), "w") as f:
        f.write("\n".join(class_names))


def compute_normalization(data_dir):
    """Compute per-channel mean and std from training data."""
    train_data = np.load(os.path.join(data_dir, "train_data.npy"))
    # shape: (N, C, H, W), values 0-255
    train_float = train_data.astype(np.float32) / 255.0
    mean = train_float.mean(axis=(0, 2, 3))
    std = train_float.std(axis=(0, 2, 3))
    print(f"Channel means: {mean}")
    print(f"Channel stds:  {std}")

    # save for use in training
    norm = {"mean": mean.tolist(), "std": std.tolist()}
    import json
    with open(os.path.join(data_dir, "normalization.json"), "w") as f:
        json.dump(norm, f, indent=2)
    return mean, std


def main():
    parser = argparse.ArgumentParser(description="Data preparation")
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    parser.add_argument("--output", "-o", default="data/", help="Output directory")
    # TODO: add custom dataset support with --data-dir
    args = parser.parse_args()

    if args.dataset == "cifar10":
        download_cifar10(args.output)
        compute_normalization(args.output)
    else:
        print(f"Dataset {args.dataset} not implemented yet.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
