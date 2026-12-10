# Agent guide

## Working rules

Keep README.md to a brief overview and the shortest human setup/run path.
Keep technical guidance and verification here, concise and about the current
state. Prefer source/script references over duplicating implementation or defaults.

The runtime is C++20: Habitat/Magnum capture, Stella/g2o/FBoW tracking,
Fast-FoundationStereo through ONNX Runtime/MIGraphX, VDBFusion/OpenVDB meshing,
and an OGRE viewer. Python is for model preparation and verification.

- Preserve OGRE; do not add Rerun, Rust, CUDA, TensorRT, or OptiX dependencies.
- Never silently substitute CPU inference, classical stereo, simulator depth,
  or synthetic outputs when the requested model/provider is unavailable.
- Movement uses Bullet scene geometry. Keep navigation meshes, pathfinding,
  Recast, and Detour out of the build and runtime.
- Preserve `src/runtime/LICENSE.BSD` and supplied dependency/model licenses.

## Build and configuration

Follow [README.md](README.md) for prerequisites and the full build. The root
superbuild pins fetched dependencies in `build/upstream/` and builds vendored
Habitat from `src/habitat-sim/`. Make upstream fixes reproducible in `cmake/`;
never rely on edits made only in a build checkout. Keep `PatchStella.cmake`
compatible with the pinned revision and tracking/relocalization tests.

For runtime-only changes after a full build:

```bash
cmake --build build/runtime_ep --parallel 4
cmake --install build/runtime_ep
```

`params/habitat-sim/pipeline.yaml` controls calibration and runtime settings.
Paths resolve relative to the configuration file. `runtime_assets` refreshes the
installed parameters/models/assets and preserves installed scenes when source
payloads are absent. Keep installation cleanup within the local prefix.

`scripts/install_amd_runtime.py` stages the native AMD SDK; point
`ONNXRUNTIME_ROOT` at it. The system CPU ORT SDK does not provide AMD inference.
Keep ORT headers/libraries compatible and use MIGraphX dictionary options.
FP32 and `MIGRAPHX_DISABLE_MLIR=1` are defaults; set compiler options before EP
loading and validate precision/compiler changes against an FP32 reference.
GPU checks need `/dev/kfd` and `/dev/dri`; GUI checks need X sockets. Sandbox
visibility can differ from the host.

## Contracts to preserve

- Calibration, capture, and export shapes must agree. Inputs are static float32
  RGB NCHW `left_image`/`right_image`, with external ImageNet normalization;
  Habitat BGR8 is converted by the runtime. Output `disparity` is `[1,1,H,W]`
  in pixels. Dimensions are divisible by 32; no silent resizing. Habitat
  requires square pixels and a centered principal point. Metric depth is
  `fx * baseline / disparity`; reject invalid and out-of-range values.
- Use `scripts/export_ffs_onnx.py` and its `onnx_compat.py` lowering for MIGraphX
  compatibility. Weights are separate artifacts; see [models/README.md](models/README.md).
- Tracking has a two-frame FIFO that rejects overflow; depth and mapping use
  single-slot latest-frame mailboxes. Keep tracking independent of inference.
  Carry images, timestamp, and their corresponding pose together through fusion.
- Stella returns camera-to-world `T_wc`; do not invert it. Apply the fixed Z-up
  display transform. Ground-truth pose and simulator depth require explicit
  selection. Lost poses skip fusion; a new SLAM origin starts a fresh TSDF and
  trajectory. Keep live insets/controls working during loss and mouse dragging,
  show tracking status, hide invalid frusta, and retain the last valid mesh.
- One mapping worker owns OpenVDB integration and extraction. Retain keyframe
  anchors and depth journals for replay after translation or rotation corrections;
  never fuse different map origins. Journal/sparse-map storage grows with coverage.
- WASD and Z/X use the same sphere sweep and sliding against scene geometry.
  Horizontal movement preserves altitude; the sphere encloses both cameras.
  Startup requires `simulator.initial_position_m` in scene coordinates.
- Show the stereo preview before neural initialization and print flushed stdout
  progress during long startup stages. Normal shutdown drains accepted work and
  saves `output_mesh`; worker failures exit nonzero. Export overwrites the file,
  so verification must preserve existing reconstructions.

## Verification

Run from the repository root. For documentation/whitespace, check links, paths, and
`git diff --check`; do not rebuild. For code/build changes, run relevant checks
below. CI commands and the screenshot workflow are in
[.github/workflows/test-ci.yml](.github/workflows/test-ci.yml).

Test tools, when needed:

```bash
sudo apt-get install -y --no-install-recommends \
  python3-onnx python3-numpy python3-opencv xauth xvfb imagemagick
```

Core checks (CTest includes real Stella loss/recovery and needs the prepared
FBoW vocabulary):

```bash
ctest --test-dir build --output-on-failure
python3 tests/onnx_compat.py
python3 tests/neural_contract.py build/runtime_ep/depth_probe
```

Require GPU execution with `--require-migraphx` on the neural contract check.
Generated test models verify the adapter, not learned stereo quality or speed.

For GUI checks, use a separate configuration with its own `output_mesh` and
correct asset/model paths. Geometry/viewer and stationary tracking checks:

```bash
xvfb-run -a ./install/bin/stereoMeshHabitatViewer \
  --config=/path/to/test.yaml --logtostderr=1 \
  --habitat_scene=data/scene_datasets/habitat-test-scenes/apartment_1.glb \
  --pose_source=ground_truth --depth_source=simulator \
  --habitat_max_frames=20 --require_mesh=true

xvfb-run -a ./install/bin/stereoMeshHabitatViewer \
  --config=/path/to/test.yaml --logtostderr=1 \
  --habitat_scene=data/scene_datasets/habitat-test-scenes/apartment_1.glb \
  --pose_source=stella --depth_source=simulator --visualize=false \
  --habitat_max_frames=60 --require_mesh=true --require_tracking=true
```

Inspect screenshots for mesh, trajectory/frusta, and both stereo insets. Tracking
must have at least ten tracked frames, no loss, and no resets; integration alone
is insufficient. For startup changes, also verify the early preview and periodic
stdout progress without `--logtostderr`. For simulator dependency changes, check
binary/library symbols and link commands for navigation/Recast/Detour code.

For actual neural depth, use calibrated captures:

```bash
./build/runtime_ep/depth_probe params/habitat-sim/pipeline.yaml \
  models/fast_foundationstereo.onnx left.png right.png migraphx
```

The provider argument `cpu` selects explicit CPU diagnostics; an optional output
path saves metric depth. Validate scale against simulator geometry and measure
warm-cache inference before claiming model accuracy or real-time performance.
