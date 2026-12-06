"""Equivalent ONNX operators for the pinned Fast-FoundationStereo export."""

import numpy as np
import onnx
from onnx import helper, numpy_helper


def lower_transposed_convolutions(model):
    """Replace static, ungrouped ConvTranspose with zero insertion and Conv.

    MIGraphX 2.16's transposed convolution produces incorrect decoder values
    on the target Radeon. This preserves the learned weights and exact
    convolution semantics using ordinary GPU convolutions in 2D and 3D.
    """
    model = onnx.shape_inference.infer_shapes(model)
    shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in list(model.graph.input) + list(model.graph.value_info)
    }
    initializers = {value.name: value for value in model.graph.initializer}
    nodes = []
    for node in model.graph.node:
        if node.op_type != "ConvTranspose":
            nodes.append(node)
            continue

        attrs = {
            attr.name: helper.get_attribute_value(attr) for attr in node.attribute
        }
        weight = numpy_helper.to_array(initializers[node.input[1]])
        ndim = weight.ndim - 2
        shape = shapes[node.input[0]]
        spatial = shape[2:]
        if (
            ndim not in (2, 3)
            or len(shape) != ndim + 2
            or any(dim <= 0 for dim in spatial)
            or attrs.get("group", 1) != 1
            or any(dim != 1 for dim in attrs.get("dilations", [1] * ndim))
            or attrs.get("auto_pad", b"NOTSET") != b"NOTSET"
            or "output_shape" in attrs
        ):
            raise ValueError(f"Unsupported transposed convolution: {node.name}")
        strides = attrs.get("strides", [1] * ndim)
        pads = attrs.get("pads", [0] * (2 * ndim))
        extra = attrs.get("output_padding", [0] * ndim)
        conv_pads = [weight.shape[2 + i] - 1 - pads[i] for i in range(ndim)] + [
            weight.shape[2 + i] - 1 - pads[ndim + i] + extra[i]
            for i in range(ndim)
        ]
        if min(conv_pads) < 0:
            raise ValueError(f"Unsupported transposed-convolution crop: {node.name}")
        tag = node.name + "/portable"

        def constant(suffix, value):
            name = tag + "/" + suffix
            model.graph.initializer.append(
                numpy_helper.from_array(np.asarray(value, dtype=np.int64), name)
            )
            return name

        # Separate each spatial coordinate from its inserted zeros, pad the
        # singleton axes, then fold them back into the spatial dimensions.
        expanded = shape[:2] + [value for dim in spatial for value in (dim, 1)]
        rank = len(expanded)
        zero_pads = [0] * (2 * rank)
        for axis, stride in enumerate(strides):
            zero_pads[rank + 3 + 2 * axis] = stride - 1
        dense = shape[:2] + [dim * stride for dim, stride in zip(spatial, strides)]
        names = [
            tag + "/" + suffix for suffix in ("reshape", "pad", "dense", "inserted")
        ]
        nodes.extend(
            [
                helper.make_node(
                    "Reshape",
                    [node.input[0], constant("expanded_shape", expanded)],
                    [names[0]],
                    name=names[0],
                ),
                helper.make_node(
                    "Pad",
                    [names[0], constant("pads", zero_pads)],
                    [names[1]],
                    name=names[1],
                ),
                helper.make_node(
                    "Reshape",
                    [names[1], constant("dense_shape", dense)],
                    [names[2]],
                    name=names[2],
                ),
                helper.make_node(
                    "Slice",
                    [
                        names[2],
                        constant("starts", [0] * ndim),
                        constant(
                            "ends",
                            [
                                (dim - 1) * stride + 1
                                for dim, stride in zip(spatial, strides)
                            ],
                        ),
                        constant("axes", list(range(2, ndim + 2))),
                    ],
                    [names[3]],
                    name=names[3],
                ),
            ]
        )
        # Conv uses [output, input, ...] weights and reversed spatial kernels.
        weight_name = tag + "/weight"
        flipped = np.swapaxes(weight, 0, 1)[
            (slice(None), slice(None)) + (slice(None, None, -1),) * ndim
        ].copy()
        model.graph.initializer.append(numpy_helper.from_array(flipped, weight_name))
        nodes.append(
            helper.make_node(
                "Conv",
                [names[3], weight_name] + list(node.input[2:]),
                list(node.output),
                name=tag + "/Conv",
                kernel_shape=list(weight.shape[2:]),
                pads=conv_pads,
                strides=[1] * ndim,
            )
        )

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input}
    used.update(output.name for output in model.graph.output)
    kept = [value for value in model.graph.initializer if value.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    onnx.checker.check_model(model)
    return model
