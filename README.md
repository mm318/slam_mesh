# Live Stereo Mesh

Reconstruct a live 3D mesh from Habitat-Sim stereo cameras, with camera tracking
and an interactive OGRE viewer. GPU depth inference runs on AMD ROCm.

## Quickstart

Run these commands from the repository root on Ubuntu 26.04 with ROCm 7.14.1
installed under `/opt/rocm` and a graphical desktop session.

### 1. Install dependencies

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  build-essential cmake pkg-config git git-lfs python3 \
  libboost-iostreams-dev libeigen3-dev libtbb-dev \
  libopencv-dev libgflags-dev libgoogle-glog-dev \
  libyaml-cpp-dev libspdlog-dev libsqlite3-dev libsuitesparse-dev libopenvdb-dev \
  libonnxruntime-dev patchelf \
  libogre-1.12-dev libegl-dev libgl1-mesa-dev libglfw3-dev libopenexr-dev \
  libx11-dev libxi-dev libxrandr-dev libxinerama-dev libxcursor-dev libxxf86vm-dev
```

### 2. Prepare the runtime, scene, and model

```bash
python3 scripts/install_amd_runtime.py
python3 scripts/prepare_models.py --vocabulary
git lfs install
bash assets/habitat-sim/tools/download_habitat_test_scenes.sh
```

Obtain a Fast-FoundationStereo checkpoint from the
[upstream model downloads](https://github.com/NVlabs/Fast-FoundationStereo#pretrained-models).
In a Python environment with ROCm PyTorch and torchvision installed, export it:

```bash
python -m pip install -r scripts/export-requirements.txt
python scripts/export_ffs_onnx.py \
  --checkpoint /path/to/model_best_bp2_serialize.pth
```

With CPU-only PyTorch, add `--device cpu` to the export command.

Already have a 640×480 ONNX export? Put it at
`models/fast_foundationstereo.onnx` and skip the export commands.

### 3. Build and run

```bash
cmake -S . -B build -DONNXRUNTIME_ROOT="$PWD/build/amd-sdk"
cmake --build build --parallel 4
./install/bin/stereoMeshHabitatViewer \
  --habitat_scene=data/scene_datasets/habitat-test-scenes/apartment_1.glb
```

To use Habitat's exact camera pose and avoid visual tracking loss while keeping
neural stereo depth, run:

```bash
./install/bin/stereoMeshHabitatViewer \
  --habitat_scene=data/scene_datasets/habitat-test-scenes/apartment_1.glb \
  --pose_source=ground_truth
```

Move with **WASD**, move down/up with **Z/X**, and look with the arrow keys or
mouse drag. The reconstruction window supports orbit and pan. Press **Esc** to
quit and save the mesh to `install/build/scene.ply`.

Settings live in [pipeline.yaml](params/habitat-sim/pipeline.yaml). After changing
settings or replacing models, run `cmake --build build --target runtime_assets`
to update the installed copy.
