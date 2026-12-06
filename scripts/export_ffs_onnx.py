#!/usr/bin/env python3
"""Export the pinned Fast-FoundationStereo graph using an offline Python environment."""

import argparse
import importlib.util
import pathlib
import sys
from prepare_models import ROOT, fetch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--valid-iters", type=int, default=6)
    parser.add_argument("--max-disp", type=int, default=192)
    parser.add_argument("--output", type=pathlib.Path, default=ROOT / "models")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Offline export device; cuda also selects AMD GPUs with ROCm PyTorch",
    )
    args = parser.parse_args()
    if args.height <= 0 or args.width <= 0 or args.height % 32 or args.width % 32:
        parser.error("Positive dimensions divisible by 32 are required")
    if not args.checkpoint.is_file():
        parser.error("Checkpoint file does not exist")
    source = fetch("ffs")

    # Reuse the pinned exporter's wrapper and ONNX-compatible cost-volume
    # builders, with device selection independent of the live inference backend.
    sys.path.insert(0, str(source))
    spec = importlib.util.spec_from_file_location(
        "ffs_single_onnx_export", source / "scripts/make_single_onnx.py"
    )
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    torch = upstream.torch
    if args.device == "cpu":
        torch.set_num_threads(8)
    model = torch.load(
        str(args.checkpoint.resolve()), map_location="cpu", weights_only=False
    )
    model.args.max_disp = args.max_disp
    model.args.valid_iters = args.valid_iters
    model.args.mixed_precision = False
    model.to(args.device).eval()
    wrapper = upstream.FastFoundationStereoSingleOnnx(model).to(args.device).eval()
    upstream._fs_module.normalize_image = lambda image: image
    upstream._fs_module.build_gwc_volume_optimized_pytorch1 = (
        upstream._build_gwc_volume_onnx
    )
    upstream._fs_module.build_concat_volume_optimized_pytorch1 = (
        upstream._build_concat_volume_onnx
    )

    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / "fast_foundationstereo.onnx"
    shape = (1, 3, args.height, args.width)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (
                torch.randn(shape, device=args.device),
                torch.randn(shape, device=args.device),
            ),
            str(model_path),
            opset_version=17,
            input_names=["left_image", "right_image"],
            output_names=["disparity"],
            do_constant_folding=True,
            dynamo=False,
        )
    import onnx
    from onnx_compat import lower_transposed_convolutions

    onnx.save(lower_transposed_convolutions(onnx.load(model_path)), model_path)
    config = upstream.OmegaConf.to_container(model.args)
    config["image_size"] = [args.height, args.width]
    with (args.output / "fast_foundationstereo.yaml").open("w") as stream:
        upstream.yaml.safe_dump(config, stream)
    print(
        "Exported model. Match pipeline.yaml calibration and validate MIGraphX with depth_probe."
    )


if __name__ == "__main__":
    main()
