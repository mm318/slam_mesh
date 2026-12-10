# Agent guide

## Documentation and scope

Keep README.md limited to a brief project overview and the shortest practical
path from a clean checkout to running the application. Put verification,
architecture, dependency internals, and implementation caveats in this file.
Describe the current state; omit migration history and past test results.
Keep user setup commands consistent with the scripts and CI.

For documentation or whitespace-only edits, check links, command paths, and
`git diff --check`; do not rebuild the full stack. Run the relevant checks below
when changing runtime code or build behavior.

## Stack and repository layout

The live runtime is a C++20 executable with these components:

- Stella VSLAM, g2o, and FBoW: stereo pose tracking and loop closure.
- Fast-FoundationStereo, ONNX Runtime, and MIGraphX/ROCm: dense disparity.
- VDBFusion and OpenVDB: sparse CPU TSDF integration and triangle meshing.
- Habitat-Sim, Magnum, Corrade, and GLFW: simulation, controls, and capture.
- OGRE/OpenGL: reconstruction, trajectories, camera frusta, and stereo insets.

Use the OGRE viewer. Do not introduce Rerun, Rust, CUDA, TensorRT, or OptiX
runtime dependencies. Python is for model preparation and verification.
Do not silently substitute CPU inference, classical stereo, simulator depth,
or synthetic model outputs when the requested model/provider is unavailable.
Preserve the Habitat/OGRE code's BSD license in `src/runtime/LICENSE.BSD`.

Relevant paths:

- `CMakeLists.txt`: dependency superbuild and pinned upstream revisions.
- `src/habitat-sim/`: vendored simulator source and dependencies.
- `src/runtime/HabitatViewer.cpp`: interactive capture, CLI, and display worker.
- `src/runtime/Config.*`: shared calibration, configuration, and pose conversion.
- `src/runtime/Depth.*`: ONNX contract, preprocessing, inference, and unprojection.
- `src/runtime/Pipeline.*`: tracking, depth, fusion, mesh export, and replay.
- `src/runtime/Queue.hpp`: bounded tracking FIFO and downstream mailboxes.
- `src/runtime/viewer/`: standalone render data and OGRE renderer.
- `params/habitat-sim/pipeline.yaml`: maintained runtime configuration.
- `assets/habitat-sim/`: scene download tools and maintained runtime assets.
- `scripts/`: native AMD SDK staging and model preparation/export.
- `tests/`: geometry, queue, TSDF, and ONNX contract checks.
- `.github/workflows/test-ci.yml`: CPU CI, tracking regression, and viewer capture.

## Build and installation

The root build fetches pinned g2o, Stella (including FBoW), and VDBFusion into
`build/upstream/`. It builds Habitat from its vendored source. Keep patches to
fetched code reproducible in `cmake/`, rather than editing only a build checkout.

```bash
cmake -S . -B build -DONNXRUNTIME_ROOT="$PWD/build/amd-sdk"
cmake --build build --parallel 4
```

The SDK must be staged first; the README contains system prerequisites and setup.
The runtime subproject is built at `build/runtime_ep/`. Its installed entrypoint
is `install/bin/stereoMeshHabitatViewer`. Test targets are enabled by the root
`BUILD_TESTING` option.

Stella uses g2o and FBoW. CUDA feature extraction and upstream viewer/example
applications are disabled. `BUILD_STEREO_MESH_SUPPORT` enables Habitat's
Magnum GLFW/Text support without building upstream GUI applications. VDBFusion's
C++ sources use system OpenVDB; Open3D is not a runtime dependency.

`runtime_assets` copies parameters, available model artifacts, and Habitat assets
into `install/`. It rewrites the installed `habitat_root` to `install/habitat-sim`
and keeps installed scenes if the source scene payload is absent.
Configuration paths resolve relative to the configuration file. The default mesh
output is `build/scene.ply` for the source configuration and
`install/build/scene.ply` for the installed configuration.

```bash
cmake --build build --target runtime_assets
```

Installation cleanup is scoped to named artifacts in the dedicated local
installation prefix. Do not uninstall system-wide packages as part of cleanup.

### AMD runtime packaging

`scripts/install_amd_runtime.py` stages AMD ONNX Runtime 1.23.2 and MIGraphX 2.16
for ROCm 7.14.1. It verifies wheel SHA-256 checksums, extracts native libraries,
and pairs them with installed ORT 1.23 C++ headers. No Python runtime bindings
are installed. `patchelf` fixes the provider's search path so it finds adjacent
MIGraphX libraries and `/opt/rocm/lib`. CMake installs the staged shared libraries,
GPU kernel payloads, and supplied licenses into the local runtime tree.

For a different ROCm release, pass a compatible MIGraphX-enabled C++ distribution
as `ONNXRUNTIME_ROOT`, with headers in `include/` and libraries in `lib/`. The
adapter uses the MIGraphX dictionary-options API supported by the staged AMD
build. Keep SDK headers and libraries compatible. SDK selection invalidates
cached header/library discovery to resolve the selected distribution.

The system `libonnxruntime-dev` can compile and run CPU checks but does not supply
AMD inference. CPU CI configures with `cmake -S . -B build` and runs explicit
simulator-depth modes. GPU runs require access to `/dev/kfd` and `/dev/dri`;
sandbox visibility can differ from the host. Xvfb also needs access to X sockets.

## Model and calibration contracts

`models/` artifacts are ignored except for documentation and the vocabulary
license. Prepare the pinned compatible vocabulary with:

```bash
python3 scripts/prepare_models.py --vocabulary
```

The exporter fetches a pinned Fast-FoundationStereo checkout and reuses its
single-graph wrapper and ONNX-compatible cost-volume builders. Defaults are
opset 17, 640×480, six refinement iterations, and maximum disparity 192.
Export requires a separate Python environment with PyTorch/torchvision and
`scripts/export-requirements.txt`. `--device cpu` supports CPU-only PyTorch;
the default `--device cuda` uses ROCm PyTorch on AMD GPUs. Export device choice
does not change the live MIGraphX backend. The export environment is not linked
into the C++ executable. `scripts/onnx_compat.py` lowers the decoder's 2D/3D
transposed convolutions to equivalent zero insertion and ordinary convolutions
for correct MIGraphX 2.16 execution. It preserves weights, bias, padding, and
output padding. Checkpoint weights are separate from the
repository; research and commercial checkpoints have different upstream terms.
Use a trusted checkpoint and preserve the supplied licenses.

The ONNX contract is strict:

- Inputs: `left_image`, `right_image`, float32 NCHW `[1, 3, H, W]`.
- RGB ImageNet normalization is external to the graph. For pixel values 0–255,
  mean is `[123.675, 116.28, 103.53]` and standard deviation is
  `[58.395, 57.12, 57.375]`.
- Output: `disparity`, float32 `[1, 1, H, W]`, in pixels.
- Habitat supplies BGR8; the runtime converts channels during normalization.
- Input shapes must match calibration, and dimensions must be divisible by 32.
  Dynamic dimensions and silent image resizing are rejected.
- Metric depth is `fx * baseline / disparity`. Invalid, nonpositive, nonfinite,
  and out-of-range depths are excluded from unprojection.

`pipeline.yaml` supplies capture geometry, Stella calibration, model paths,
depth bounds, fusion parameters, and startup pose. Habitat FOV and Stella camera
configuration are generated from the same intrinsics. Capture is 640×480.
The Habitat bridge requires square pixels and a centered principal point.
Re-export and update calibration together when changing shape.

MIGraphX inference uses FP32 by default and disables CPU EP fallback.
`migraphx_fp16_enable` selects optional FP16 conversion; validate the actual
model against an FP32 reference before enabling it. Compiled graph
partitions are cached below `cache_dir`, separated by model-export identity,
precision, and GPU compilation path. The default `MIGRAPHX_DISABLE_MLIR=1` uses
MIOpen/rocBLAS GPU kernels without the optional rocMLIR kernel tuner. An explicit
environment value of `0` enables rocMLIR. Keep this setting in place before
loading the EP.
Do not report successful provider detection or test-model execution as proof of
Fast-FoundationStereo accuracy or throughput.

## Runtime invariants

Tracking uses a bounded two-frame FIFO. An overloaded tracker rejects new capture
submissions and reports the count at shutdown. Depth and mapping each use a
single-slot latest-frame mailbox. Keep tracking independent of inference/fusion.
Images, timestamp, and the exact capture pose travel in one packet; never pair
completed depth with the latest unrelated camera pose.

Stella returns camera-to-world `T_wc`; do not invert it. A fixed transform maps
its initial OpenCV camera frame into the Z-up display frame. Tracking is
stereo-only. Ground truth is an explicit verification mode. Tracking loss skips
fusion. If Stella resets its coordinate frame, start a fresh TSDF and displayed
trajectory; never fuse observations from different map origins together.

Live stereo insets are published from capture, including frames rejected by
the tracking queue. They remain live during tracking loss; display snapshots
do not feed mapping. The reconstruction title reports tracking state, and
camera frusta are hidden without a valid pose. Loss pauses new fusion until
Stella relocalizes; the last valid mesh and trajectory remain visible. Mouse
orbit/pan does not suspend live display updates. The simulator window is named
`Habitat Stereo View`.

`cmake/PatchStella.cmake` ensures pose optimization runs when all visible
landmarks are already matched and applies the normal minimum-inlier checks.
It also registers initial root keyframes in the BoW database for relocalization.
Relocalization refines and validates existing matches even when every visible
landmark is already associated and projection search finds no extra candidates.
Keep the checked patch in sync with any upstream revision change.

One mapping worker owns both integration and mesh extraction, avoiding concurrent
OpenVDB mutation. Extraction is throttled by `mapping.mesh_every`. The OGRE
renderer computes triangle normals for shading. Geometry fusion does not bake
RGB into voxels; stereo images remain available in the viewer insets. Space
carving defaults off because of CPU cost and is not a full dynamic-object filter.

Compressed metric depth is journaled below `cache_dir/replay/`. Replay anchors
are kept in Stella's graph. Translation or rotation corrections trigger TSDF
reconstruction from all journaled observations in the active map epoch. Replay
runs on the mapping worker while tracking continues and pending depth is
replaced by newer results. Sparse-map/keyframe metadata and disk use grow with
coverage; total memory/disk use is not constant for an unbounded scene. Preserve
journals for diagnostics or remove them between sessions when no longer needed.

Shutdown drains accepted work and exports a final mesh. Worker exceptions must
terminate the application with a nonzero status.

Startup stages write flushed messages directly to stdout, independently of glog
settings. `StartupProgress.hpp` reports elapsed time every five seconds during
blocking initialization and stops its reporting thread immediately when the
stage completes or throws. The Habitat stereo preview is presented before
neural model initialization; first-depth and first-mesh messages identify when
live reconstruction starts producing results.

Mesh export runs on normal shutdown, including Esc; it does not periodically
save the live mesh. `output_mesh` selects the PLY file, which is overwritten on
each export. The application prints the resolved path at startup and confirms
the vertex/triangle counts after saving. A forced process termination does not
run this export.

WASD and Z/X use the same Bullet sphere sweep against actual scene geometry.
`SceneMotion.hpp` limits the full requested displacement, then slides remaining
motion along up to three contact planes. Diagonal input is normalized. The
collision sphere encloses both stereo cameras plus near-plane clearance; its
radius is 20 cm with the default calibration. Horizontal movement preserves
camera altitude. The viewer does not step a dynamics simulation.

Habitat has no navigation configuration, pathfinder, navigation-mesh loading,
generation, serialization, or visualization APIs. The simulator builds without
Recast or Detour. Startup requires `simulator.initial_position_m` in scene
coordinates; optional default yaw uses scene geometry bounds. Only scene
collision geometry governs movement. Navigation sidecars are excluded from
installed runtime assets.

For simulator dependency changes, check the executable and `libhabitat_sim.a`
with `nm -C`: neither may contain `esp::nav::`, `PathFinder`, `NavMesh`, or
Recast/Detour implementation symbols. Their libraries must not appear in the
runtime link command.

## Verification

Run from the repository root. Install test-only tools when needed:

```bash
sudo apt-get install -y --no-install-recommends \
  python3-onnx python3-numpy python3-opencv xauth xvfb imagemagick
```

### Geometry and ONNX contract

```bash
ctest --test-dir build --output-on-failure
python3 tests/onnx_compat.py
python3 tests/neural_contract.py build/runtime_ep/depth_probe
```

The C++ checks cover disparity/depth scale, invalid-value masking, plane
unprojection, a 90-degree pose/display transform, RGB normalization, queue
capacity/order/shutdown, and VDBFusion plane meshing. Scene-motion checks use
real Bullet sphere sweeps to cover all six directions, held keys, large steps,
wall/floor sliding, corners, sloped surfaces, constant altitude, and narrow gaps.
Tracking-display checks use real Stella and the installed FBoW vocabulary with
generated rectified stereo, blank frames, and an explicit simulator-depth test
source. They verify live insets during loss, retained geometry, fusion pausing,
and recovery through normal relocalization without a map reset.
The export compatibility check compares 2D/3D decoder lowering against ONNX's independent reference
backend, including bias and asymmetric/output padding. The neural contract check
exercises the real C++ ONNX path with a generated model, including metric scale and
rejection of invalid tensors/missing models. It does not test learned depth.
Require successful GPU execution, rather than just provider availability, with:

```bash
python3 tests/neural_contract.py build/runtime_ep/depth_probe --require-migraphx
```

### Simulator geometry and viewer

Use explicit ground-truth pose and simulator depth to isolate fusion/rendering
without neural model weights or an AMD device:

```bash
xvfb-run -a ./install/bin/stereoMeshHabitatViewer \
  --logtostderr=1 \
  --habitat_scene=data/scene_datasets/habitat-test-scenes/apartment_1.glb \
  --pose_source=ground_truth --depth_source=simulator \
  --habitat_max_frames=20 --require_mesh=true
```

For viewer changes, follow the screenshot workflow in
`.github/workflows/test-ci.yml` and inspect the captured image. Check the mesh,
trajectory/frusta, and stereo insets, not merely process startup.
For neural startup changes, also check stdout without `--logtostderr`: confirm
the stereo preview appears before model initialization completes and stages
lasting over five seconds print elapsed-time updates. Use a separate test
configuration with its own `output_mesh` to preserve existing reconstructions.

### Stella tracking

Isolate tracking from neural depth. This stationary-camera regression requires
at least ten tracked frames, no tracking loss, and no map resets:

```bash
xvfb-run -a ./install/bin/stereoMeshHabitatViewer \
  --logtostderr=1 \
  --habitat_scene=data/scene_datasets/habitat-test-scenes/apartment_1.glb \
  --depth_source=simulator --visualize=false \
  --habitat_max_frames=60 --require_mesh=true --require_tracking=true
```

Inspect tracking/integration/rejection/reset counts. A nonzero integration count
alone does not establish continuous tracking.

### Actual stereo model

Use captured, calibrated stereo pairs to test the real model:

```bash
./build/runtime_ep/depth_probe params/habitat-sim/pipeline.yaml \
  models/fast_foundationstereo.onnx left.png right.png migraphx
```

The provider argument `cpu` selects CPU inference for diagnostics. The probe
reports initialization and inference times; an optional following output path
such as `depth.yml.gz` saves the metric depth matrix with OpenCV FileStorage for
numerical comparisons. Validate metric depth against simulator geometry and
measure warm-cache inference before claiming model accuracy or real-time
performance. Checkpoint/exported weights are not supplied by a clean repository.
