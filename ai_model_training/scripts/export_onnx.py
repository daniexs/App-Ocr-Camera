"""Export a trained checkpoint and compare ONNX Runtime output to PyTorch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data import LABELS
from src.model import KtpBiLstm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("exports/ktp_token_classifier.onnx"))
    parser.add_argument("--quantize", action="store_true", help="Apply ONNX Runtime dynamic quantization after FP32 validation")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint missing: {args.checkpoint}. Train and evaluate first.")
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as error:
        raise SystemExit("Install onnx and onnxruntime from requirements.txt before export.") from error

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = KtpBiLstm(checkpoint["feature_size"], len(checkpoint["labels"]), checkpoint["hidden_size"]).eval()
    model.load_state_dict(checkpoint["state_dict"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    example_features = torch.zeros((1, 4, checkpoint["feature_size"]), dtype=torch.float32)
    example_lengths = torch.tensor([4], dtype=torch.long)
    torch.onnx.export(
        model, (example_features, example_lengths), str(args.output),
        input_names=["features", "lengths"], output_names=["logits"],
        dynamic_axes={"features": {0: "batch", 1: "sequence"}, "lengths": {0: "batch"}, "logits": {0: "batch", 1: "sequence"}},
        opset_version=17,
        dynamo=False,
    )
    graph = onnx.load(str(args.output)); onnx.checker.check_model(graph)
    sample = np.random.default_rng(42).normal(size=(1, 7, checkpoint["feature_size"])).astype(np.float32)
    length = np.array([7], dtype=np.int64)
    with torch.no_grad():
        expected = model(torch.from_numpy(sample), torch.from_numpy(length)).numpy()
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    actual = session.run(["logits"], {"features": sample, "lengths": length})[0]
    max_error = float(np.max(np.abs(expected - actual)))
    if not np.allclose(expected, actual, atol=1e-4, rtol=1e-4):
        args.output.unlink(missing_ok=True)
        raise SystemExit(f"ONNX validation failed; max absolute difference={max_error:.8f}. Artifact removed.")
    metadata = {
        "model_version": "0.1.0", "format": "ONNX", "opset": 17,
        "labels": checkpoint["labels"], "feature_size": checkpoint["feature_size"],
        "inputs": {"features": "float32 [batch, sequence, 2053] (2048 hashed character n-gram bins + normalized xyxy + OCR confidence)", "lengths": "int64 [batch]"},
        "output": "float32 logits [batch, sequence, label_count]",
        "validation_max_abs_error": max_error,
        "tokenization": "Unicode casefold, wrap token in ^$, UTF-8 FNV-1a hashes for character 1/2/3-grams into 2048 bins; see src/data.py",
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Validated FP32 ONNX export: {args.output} (max abs error {max_error:.8g})")
    if args.quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantized = args.output.with_name(args.output.stem + ".int8.onnx")
        quantize_dynamic(str(args.output), str(quantized), weight_type=QuantType.QInt8)
        quantized_session = ort.InferenceSession(str(quantized), providers=["CPUExecutionProvider"])
        quantized_result = quantized_session.run(["logits"], {"features": sample, "lengths": length})[0]
        metadata["quantized_validation_max_abs_error"] = float(np.max(np.abs(expected - quantized_result)))
        quantized.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Quantized model saved: {quantized}; output difference recorded in metadata.")


if __name__ == "__main__":
    main()
