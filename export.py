#!/usr/bin/env python3
"""
Export trained model to ONNX format.
Includes validation to make sure the exported model matches PyTorch output.

Usage:
    python export.py --checkpoint checkpoints/best.pt --output model.onnx
    python export.py --checkpoint checkpoints/best.pt --output model.onnx --quantize

ONNX is nice because you can run inference on ROCm (via onnxruntime-rocm)
or on CPU without needing the full PyTorch stack.
"""

import argparse
import os
import sys

import numpy as np
import torch
from train import build_model


def export_onnx(model, output_path, input_shape=(1, 3, 32, 32), opset_version=17):
    """Export model to ONNX."""
    model.eval()
    dummy_input = torch.randn(*input_shape).to(next(model.parameters()).device)

    print(f"Exporting to {output_path} (opset {opset_version})...")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        opset_version=opset_version,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
        # do_constant_folding=True,  # might fail with some ops
    )
    print(f"[+] Exported ONNX model ({os.path.getsize(output_path) / 1024 / 1024:.1f} MB)")


def validate_onnx(onnx_path, pytorch_model, input_shape=(1, 3, 32, 32)):
    """Check ONNX output matches PyTorch output."""
    import onnxruntime as ort

    # pytorch reference
    pytorch_model.eval()
    test_input = torch.randn(*input_shape).to(next(pytorch_model.parameters()).device)
    with torch.no_grad():
        pytorch_out = pytorch_model(test_input).cpu().numpy()

    # ONNX inference
    # try ROCm provider first, fall back to CPU
    providers = ['ROCMExecutionProvider', 'CPUExecutionProvider']
    try:
        sess = ort.InferenceSession(onnx_path, providers=providers)
    except Exception as e:
        print(f"Warning: Could not load with ROCM provider, trying CPU: {e}")
        sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    onnx_out = sess.run(None, {"input": test_input.cpu().numpy()})[0]

    # compare
    max_diff = np.abs(pytorch_out - onnx_out).max()
    print(f"Max difference between PyTorch and ONNX: {max_diff:.6f}")

    if max_diff > 1e-4:
        print("WARNING: Large difference! ONNX export might be lossy.")
        return False
    else:
        print("ONNX validation passed.")
        return True


def quantize_onnx(input_path, output_path):
    """Simple dynamic quantization for ONNX model.
    
    Reduces model size but might hurt accuracy a bit.
    Works better on CPU inference than GPU inference.
    """
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        print("ERROR: onnxruntime.quantization not available", file=sys.stderr)
        print("Install: pip install onnxruntime-tools")
        sys.exit(1)

    print(f"Quantizing {input_path}...")
    quantize_dynamic(
        input_path,
        output_path,
        weight_type=QuantType.QUInt8,
    )
    orig = os.path.getsize(input_path) / 1024 / 1024
    quant = os.path.getsize(output_path) / 1024 / 1024
    print(f"[+] Quantized: {orig:.1f} MB -> {quant:.1f} MB ({quant/orig*100:.0f}%)")


def main():
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--checkpoint", required=True, help="PyTorch checkpoint")
    parser.add_argument("--output", default="model.onnx", help="Output ONNX file")
    parser.add_argument("--quantize", action="store_true", help="Also export quantized version")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--input-size", type=int, default=32, help="Input image size")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # load model
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = build_model(num_classes=10)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)

    # export
    input_shape = (1, 3, args.input_size, args.input_size)
    export_onnx(model, args.output, input_shape, args.opset)

    # validate
    validate_onnx(args.output, model, input_shape)

    # optional quantization
    if args.quantize:
        quant_path = args.output.replace(".onnx", "_quant.onnx")
        quantize_onnx(args.output, quant_path)


if __name__ == "__main__":
    main()
