# Model artifacts

Run `python3 scripts/prepare_models.py --vocabulary` to download the pinned
FBoW ORB vocabulary. Its license is recorded in `FBoW-LICENSE`.

Export a trusted Fast-FoundationStereo checkpoint with:

```bash
python3 scripts/export_ffs_onnx.py --checkpoint /path/to/model_best_bp2_serialize.pth
```

The exporter uses the pinned upstream single-graph ONNX exporter. The resulting
`fast_foundationstereo.onnx` has static float32 NCHW ImageNet-normalized RGB
inputs named `left_image`, `right_image` and disparity output `[1,1,H,W]`.
The runtime reads BGR8 from Habitat and performs RGB conversion and normalization.

Use a Python environment with ROCm PyTorch for AMD export, or add `--device cpu`
with CPU-only PyTorch. The export device does not change live GPU inference or
introduce NVIDIA runtime dependencies into the C++ application. Model checkpoints
are separate from the source repository; follow upstream's checkpoint and license
instructions:
https://github.com/NVlabs/Fast-FoundationStereo#pretrained-models

The runtime never substitutes a synthetic or classical depth estimator when the
model or MIGraphX provider is missing. Use the explicit simulator-depth mode for
geometry verification.
