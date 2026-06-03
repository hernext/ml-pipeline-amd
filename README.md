# ml-pipeline-amd

End-to-end ML pipeline optimized for AMD GPUs.

## Stages
1. Data prep
2. Training (PyTorch + ROCm)
3. Evaluation
4. Export (ONNX)

## Quick start
```bash
pip install -r requirements.txt
python pipeline.py --config configs/cifar10.yaml
```

## Tested on
- RX 7900 XTX (24GB) ✓
- MI210 (32GB) ✓

## TODO
- Distributed training
- TensorBoard integration
- More augmentations
