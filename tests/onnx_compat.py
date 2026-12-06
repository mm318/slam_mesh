#!/usr/bin/env python3
"""Check exported decoder semantics with the independent ONNX reference backend."""

import pathlib
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from onnx_compat import lower_transposed_convolutions


def check(spatial, kernel, strides, pads, extra):
    rng = np.random.default_rng(42)
    ndim = len(spatial)
    image = rng.normal(size=(2, 3, *spatial)).astype(np.float32)
    weight = rng.normal(size=(3, 2, *kernel)).astype(np.float32)
    bias = rng.normal(size=2).astype(np.float32)
    output_shape = [
        (spatial[i] - 1) * strides[i]
        + kernel[i]
        - pads[i]
        - pads[ndim + i]
        + extra[i]
        for i in range(ndim)
    ]
    graph = helper.make_graph(
        [
            helper.make_node(
                "ConvTranspose",
                ["image", "weight", "bias"],
                ["output"],
                name="decoder",
                group=1,
                kernel_shape=kernel,
                strides=strides,
                pads=pads,
                output_padding=extra,
            )
        ],
        "decoder-semantics",
        [helper.make_tensor_value_info("image", onnx.TensorProto.FLOAT, image.shape)],
        [
            helper.make_tensor_value_info(
                "output", onnx.TensorProto.FLOAT, [2, 2, *output_shape]
            )
        ],
        [
            numpy_helper.from_array(weight, "weight"),
            numpy_helper.from_array(bias, "bias"),
        ],
    )
    original = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
    )
    lowered = lower_transposed_convolutions(original)
    expected = ReferenceEvaluator(original).run(None, {"image": image})[0]
    actual = ReferenceEvaluator(lowered).run(None, {"image": image})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-5)
    assert all(node.op_type != "ConvTranspose" for node in lowered.graph.node)


if __name__ == "__main__":
    check([3, 4], [4, 4], [2, 2], [1, 1, 1, 1], [0, 0])
    check([2, 3, 4], [3, 3, 3], [2, 2, 2], [1] * 6, [1, 1, 1])
    check([2, 3, 4], [4, 4, 4], [2, 2, 2], [1] * 6, [0, 0, 0])
    check([3, 4], [3, 4], [1, 2], [1, 0, 0, 1], [0, 1])
    print("2D/3D decoder lowering, bias, asymmetric padding, and output padding passed")
