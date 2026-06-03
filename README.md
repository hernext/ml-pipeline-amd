# ml-pipeline-amd

End-to-end ML pipeline optimized for AMD GPUs with ROCm. Data prep → training → evaluation → ONNX export.

Built with PyTorch (ROCm build) + ONNX Runtime. Tested on MI250X and MI300X.

## Pipeline stages

1. **Data prep** (`data_prep.py`) — download, preprocess, create train/val/test splits
2. **Training** (`train.py`) — PyTorch training loop with mixed precision, multi-GPU support
3. **Evaluation** (`eval.py`) — metrics, confusion matrix, per-class accuracy
4. **Export** (`export.py`) — ONNX export + validation, optional quantization

## Requirements

```bash
# ROCm-aware PyTorch (follow pytorch.org instructions for ROCm)
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.0

pip install onnx onnxruntime numpy scikit-learn matplotlib tqdm
```

## Usage

```bash
# full pipeline
python data_prep.py --dataset cifar10 --output data/
python train.py --data data/ --epochs 50 --batch-size 128 --gpus 0,1
python eval.py --checkpoint checkpoints/best.pt --data data/
python export.py --checkpoint checkpoints/best.pt --output model.onnx

# or use the run_pipeline.sh script for the whole thing
bash run_pipeline.sh
```

## Performance notes

- MI250X: ~2x A100 on our resnet50 training (FP32), ~1.5x with mixed precision
- Need `HSA_XNACK=1` for unified memory on MI300X
- Flash attention via ROCm's composable kernel gives big speedup on transformers
- Batch size can go MUCH bigger on MI300X due to 192GB VRAM

## TODO
- [ ] Add DeepSpeed integration for multi-node
- [ ] Support MIGraphX as ONNX alternative
- [ ] FP8 training on MI300X
- [ ] WandB logging
