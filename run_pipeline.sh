#!/bin/bash
# Full ML pipeline runner for AMD GPUs.
# Run this from the repo root.

set -euo pipefail

# ROCm tweaks
export HSA_XNACK=1  # needed for MI300X unified memory
export GPU_MAX_HW_QUEUES=4  # better for multi-stream workloads

echo "=== ML Pipeline (AMD GPU) ==="
echo "GPU info:"
rocm-smi --showproductname 2>/dev/null || echo "(rocm-smi not found)"

# Step 1: Data prep
echo ""
echo "=== Step 1: Data Preparation ==="
python data_prep.py --dataset cifar10 --output data/

# Step 2: Training
echo ""
echo "=== Step 2: Training ==="
python train.py --data data/ --epochs 30 --batch-size 128 --lr 0.01 --gpus 0

# Step 3: Evaluation
echo ""
echo "=== Step 3: Evaluation ==="
python eval.py --checkpoint checkpoints/best.pt --data data/ --output eval_results/

# Step 4: Export
echo ""
echo "=== Step 4: ONNX Export ==="
python export.py --checkpoint checkpoints/best.pt --output model.onnx --quantize

echo ""
echo "=== Pipeline Complete ==="
echo "  Model: model.onnx"
echo "  Eval:  eval_results/"
echo "  Checkpoints: checkpoints/"
