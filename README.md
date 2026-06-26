# Kimera Habitat Viewer

This is the `stereoVIOHabitatViewer` workflow.

Habitat-Sim source stays vendored under `src/habitat-sim`, but the maintained
runtime inputs now live outside `src/`:

- `params/habitat-sim` - viewer params and flagfiles
- `assets/habitat-sim/data` - runtime PBR configs and downloaded scenes
- `assets/habitat-sim/tools` - supported asset download scripts

The top-level build still installs the runtime tree under `install/`:

- `install/bin/stereoVIOHabitatViewer`
- `install/params/habitat-sim`
- `install/habitat-sim`

## System packages

On Ubuntu/Debian, install the packages this trimmed stack expects:

```bash
sudo apt update
sudo apt install -y \
  build-essential cmake pkg-config git git-lfs python3 \
  libboost-all-dev libeigen3-dev libtbb-dev \
  libopencv-dev libgflags-dev libgoogle-glog-dev \
  libprotobuf-dev protobuf-compiler \
  libogre-1.12-dev \
  libegl-dev libgl1-mesa-dev libglfw3-dev \
  libopenexr-dev \
  libx11-dev libxi-dev libxrandr-dev libxinerama-dev libxcursor-dev libxxf86vm-dev
```

## Layout

- `src/kimera-vio` - Kimera-VIO source with the Habitat viewer bridge
- `src/habitat-sim` - vendored Habitat-Sim source subtree
- `params/habitat-sim` - maintained viewer params
- `assets/habitat-sim` - maintained runtime assets and fetch scripts
- `build/` - CMake build trees
- `install/` - local install prefix

## What was removed

- the external Habitat-Sim checkout dependency
- the git-ignored `habitat-test-scenes` payload from the source tree
- non-viewer Kimera entrypoints and stale EuRoC runtime artifacts
- ROS-facing Voxblox pieces
- language bindings and other non-CMake build surfaces that are not used here
- CI/CD files unrelated to the local viewer workflow

Docs and examples that do not interfere with this workflow were left in place.

## Fetch Habitat assets

The supported fetch location is `assets/habitat-sim/data`, not `src/`.

Fetch the Habitat test scenes with:

```bash
git lfs install
bash assets/habitat-sim/tools/download_habitat_test_scenes.sh
```

That populates:

```text
assets/habitat-sim/data/scene_datasets/habitat-test-scenes
```

After fetching, copy the runtime inputs into the local install tree:

```bash
cmake --build build --target kimera_runtime_assets
```

The installed tree keeps its own copy under:

```text
install/habitat-sim/data/scene_datasets/habitat-test-scenes
```

You can also fetch directly into the installed runtime tree:

```bash
git lfs install
bash install/habitat-sim/tools/download_habitat_test_scenes.sh
```

## Build

Configure and build the top-level stack:

```bash
cmake -S . -B build
cmake --build build --parallel 8
```

The top-level build already runs the `kimera_runtime_assets` install-copy step.
If scenes were fetched into `assets/habitat-sim/data`, they are copied into
`install/habitat-sim` as part of that stage.

Build Habitat-Sim separately when working subproject-by-subproject:

```bash
cmake -S src/habitat-sim -B build/habitat-sim \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DHABITAT_RUNTIME_DATA_DIR="$PWD/assets/habitat-sim/data" \
  -DBUILD_ASSIMP_SUPPORT=OFF \
  -DBUILD_PYTHON_BINDINGS=OFF \
  -DBUILD_GUI_VIEWERS=OFF \
  -DBUILD_KIMERA_VIEWER_SUPPORT=ON \
  -DUSE_SYSTEM_OPENEXR=ON

cmake --build build/habitat-sim --parallel 8
```

Then build the viewer subproject directly:

```bash
cmake -S src/kimera-vio -B build/kimera-vio \
  -DCMAKE_PREFIX_PATH="$PWD/install" \
  -DCMAKE_INSTALL_PREFIX="$PWD/install" \
  -DKIMERA_BUILD_TESTS=OFF \
  -DKIMERA_DOWNLOAD_VOCABULARY=OFF \
  -DKIMERA_BUILD_LEGACY_EXAMPLES=OFF \
  -DHABITAT_SIM_ROOT="$PWD/src/habitat-sim" \
  -DHABITAT_SIM_BUILD_DIR="$PWD/build/habitat-sim"

cmake --build build/kimera-vio --target stereoVIOHabitatViewer --parallel 8
cmake --install build/kimera-vio
cmake --build build --target kimera_runtime_assets
```

## Run

`stereoVIOHabitatViewer` no longer defaults to a built-in scenario. You must
pass `--habitat_scene`.

`--habitat_scene` may be:

- an absolute path, or
- a path relative to `habitat_root` in `params/habitat-sim/SharedParams.yaml`

The maintained params file sets:

```text
habitat_root: ../../assets/habitat-sim
```

So a fetched test scene can be referenced like this:

```bash
./install/bin/stereoVIOHabitatViewer \
  --logtostderr=1 --log_prefix=0 \
  --habitat_scene data/scene_datasets/habitat-test-scenes/apartment_1.glb
```

Headless smoke run:

```bash
xvfb-run -a ./install/bin/stereoVIOHabitatViewer \
  --logtostderr=1 --log_prefix=0 \
  --habitat_scene data/scene_datasets/habitat-test-scenes/apartment_1.glb \
  --habitat_max_frames=5
```

Run from the build tree with the same scene argument:

```bash
./build/kimera-vio/stereoVIOHabitatViewer \
  --logtostderr=1 --log_prefix=0 \
  --habitat_scene data/scene_datasets/habitat-test-scenes/apartment_1.glb
```

## Notes

- `params/habitat-sim/SharedParams.yaml` is the maintained source-of-truth viewer
  config.
- the installed `SharedParams.yaml` is rewritten so `habitat_root` points at
  `install/habitat-sim`
- retained upstream docs and examples may still mention EuRoC, ROS, Docker, or
  language bindings; those paths are reference-only in this trimmed tree
