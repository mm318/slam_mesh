#!/usr/bin/env python3
"""Exercise the real C++ ONNX path, strict tensor contract, and provider failure."""
import pathlib
import re
import subprocess
import sys
import tempfile
import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
ROOT = pathlib.Path(__file__).resolve().parents[1]
probe = pathlib.Path(sys.argv[1]).resolve()
require_migraphx = "--require-migraphx" in sys.argv[2:]
with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    left = np.full((480, 640, 3), (0, 0, 255), np.uint8)
    right = np.full((480, 640, 3), (255, 0, 0), np.uint8)
    cv2.imwrite(str(tmp / "left.png"), left)
    cv2.imwrite(str(tmp / "right.png"), right)
    # Both images affect disparity through the exact model contract, including RGB normalization.
    graph = helper.make_graph([
        helper.make_node("Add", ["left_image", "right_image"], ["sum"]),
        helper.make_node("ReduceMean", ["sum"], ["mean"], axes=[1], keepdims=1),
        helper.make_node("Add", ["mean", "offset"], ["disparity"]),
    ], "stereo-contract", [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 3, 480, 640])
       for name in ("left_image", "right_image")],
       [helper.make_tensor_value_info("disparity", TensorProto.FLOAT, [1, 1, 480, 640])],
       [numpy_helper.from_array(np.array(20, dtype=np.float32), name="offset")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    path = tmp / "contract.onnx"
    onnx.save(model, path)
    cmd = [str(probe), str(ROOT / "params/habitat-sim/pipeline.yaml"), str(path),
           str(tmp / "left.png"), str(tmp / "right.png")]
    run = subprocess.run(cmd + ["cpu"], text=True, capture_output=True)
    if run.returncode: raise RuntimeError(run.stdout + run.stderr)
    match = re.search(r"Valid points=(\d+) center_depth=([\d.]+)", run.stdout)
    assert match, run.stdout
    mean, std = np.array([123.675, 116.28, 103.53]), np.array([58.395, 57.12, 57.375])
    expected_disparity = 20 + (((left[0, 0, ::-1] - mean) / std) + ((right[0, 0, ::-1] - mean) / std)).mean()
    expected_depth = 415.69219381653056 * .1 / expected_disparity
    assert int(match[1]) == 214 * 160, run.stdout
    assert abs(float(match[2]) - expected_depth) < 1e-4, (run.stdout, expected_depth)
    # An invalid static input must be rejected before inference.
    model.graph.input[0].type.tensor_type.shape.dim[3].dim_value = 608
    bad = tmp / "bad.onnx"
    onnx.save(model, bad)
    invalid = subprocess.run([str(probe), cmd[1], str(bad), cmd[3], cmd[4], "cpu"], capture_output=True, text=True)
    assert invalid.returncode != 0, "Invalid static model was accepted"
    missing = subprocess.run([str(probe), cmd[1], str(tmp / "missing.onnx"), cmd[3], cmd[4], "cpu"], capture_output=True, text=True)
    assert missing.returncode != 0 and "model missing" in missing.stderr, missing.stderr
    # On CPU-only CI, the default provider must fail explicitly, without CPU fallback.
    gpu = subprocess.run(cmd + ["migraphx"], capture_output=True, text=True)
    if gpu.returncode:
        if require_migraphx:
            raise RuntimeError("MIGraphX execution failed:\n" + gpu.stdout + gpu.stderr)
        assert "MIGraphX" in gpu.stderr or "migraphx" in gpu.stderr, gpu.stderr
    else:
        gpu_depth = re.search(r"center_depth=([\d.]+)", gpu.stdout)
        assert gpu_depth and abs(float(gpu_depth[1]) - expected_depth) < 0.003, gpu.stdout
        print("MIGraphX model execution and metric scale passed")
    print("C++ ONNX inference, metric scale, tensor rejection, and explicit provider checks passed")
