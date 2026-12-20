# Agent guide

## Working rules

Keep README.md to a brief overview and the shortest human setup/run path.
Keep technical guidance and verification here, concise and about the current
state. Prefer source/script references over duplicating implementation or defaults.

Use one blank line between C++ functions, types, and distinct logical steps,
and between CMake setup, dependency, target, installation, and test sections.
Keep related statements together; avoid consecutive blank lines. Apply this
vertical spacing to project-owned files and leave vendored formatting intact.

The runtime is C++20: Habitat/Magnum capture, Basalt stereo-inertial tracking,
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
never rely on edits made only in a build checkout. `cmake/basalt/` builds the
pinned VIO core with Sophus, cereal, magic_enum, and OpenGV, excluding upstream
GUI/ROS/offline-mapper tools. Use system Eigen, TBB, OpenCV, fmt, and JSON.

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
- `Sensors.hpp` generates central-difference IMU at 200 Hz from the SAME smooth
  camera trajectory as 20 Hz stereo. Use int64 nanoseconds on one simulation
  clock, body specific force `R_wi^T * (a_w - g_w)`, and body gyro in rad/s.
  At rest the OpenCV-aligned left-camera IMU reads `(0, -9.81, 0)`. Camera
  packets include every intervening IMU sample and lookahead beyond the image.
  Average instantaneous endpoints for Basalt's midpoint preintegration intervals;
  hold the rig stationary for gravity initialization.
  Rendering overload slows simulation time; it must not skip simulated intervals.
- Build Basalt calibration from shared YAML intrinsics and baseline: `T_i_c0`
  is identity, `T_i_c1` translates by `(+B,0,0)`. Noise/bias sigmas stay positive.
  Shift grayscale8 left by 8 for Basalt's grayscale16 optical-flow images.
- Basalt outputs `T_w_i`; compose `T_w_c0 = T_w_i * T_i_c0`. Preserve its Z-up
  gravity frame, adjusting only initial yaw/origin (rotate world velocity too). Never use ground truth to
  initialize VIO. Match RGB and output states by timestamp; retain each depth
  result's own pose. Ground-truth pose and simulator depth are explicit modes.
- Sensor input is an eight-packet FIFO; overflow is fatal instead of discarding
  IMU/stereo measurements. Basalt may skip backend frames in realtime mode;
  depth and mapping each use a latest-frame mailbox. Keep inference independent
  of VIO and cap shared TBB workers with `worker_threads`.
- Check stereo track count, finite states, speed, and bias bounds before fusion.
  Keep insets/controls live during unreliable tracking. Basalt VIO has no online
  loop closure or global pose correction/replay. Drift can accumulate. A sensor
  reset flag recreates VIO, clears trajectory/TSDF, and rejects older map epochs.
- One worker owns OpenVDB integration/extraction. After bootstrap, the motion
  gate skips frames below 1 cm AND 0.5 degrees since the last integration.
- WASD and Z/X share Bullet sphere sweeps against scene geometry. Smooth motion
  and mouse turns across IMU steps; keep the sphere enclosing both cameras.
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

Core checks include real Basalt stereo/IMU tracking, motion gating, and resets:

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
  --pose_source=basalt --depth_source=simulator --visualize=false \
  --habitat_max_frames=60 --require_mesh=true --require_tracking=true
```

Inspect screenshots for mesh, trajectory/frusta, and both stereo insets. Tracking
must have at least ten healthy tracked frames, no loss, and no resets; integration alone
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
