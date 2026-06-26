# Kimera Habitat Viewer

This tree is trimmed to the `stereoVIOHabitatViewer` use case.

The workspace now vendors the required Habitat-Sim source and runtime assets
under `src/habitat-sim/`. The build no longer depends on an external
machine-local Habitat-Sim checkout or on copied prebuilt Habitat archives.

## Supported layout

- `src/kimera-vio` - Kimera-VIO source with the Habitat viewer bridge
- `src/habitat-sim` - vendored Habitat-Sim source subtree used by the viewer
- `build/` - CMake build trees
- `install/` - local install prefix
- `install/bin/stereoVIOHabitatViewer` - installed executable
- `install/params/HabitatA2` - installed viewer params and flagfiles
- `install/habitat-sim` - installed runtime scene and PBR assets

## What was removed

- the external Habitat-Sim path dependency
- the download-generated `habitat-test-scenes` payload from git
- Kimera-Semantics
- ROS-facing Voxblox modules
- Python and Matlab bindings from vendored dependencies that are not built here
- Kimera-VIO tests and stale EuRoC runtime artifacts
- CI/CD files that were unrelated to the local viewer workflow

Docs and examples that do not interfere with this workflow were left in place.

## Download test scenes

The viewer scene payload is not tracked in upstream Habitat-Sim. Fetch it on
demand:

```bash
git lfs install
bash src/habitat-sim/tools/download_habitat_test_scenes.sh
cmake --build build --target kimera_runtime_assets
```

If you want to download straight into the installed runtime tree instead,
use:

```bash
git lfs install
bash install/habitat-sim/tools/download_habitat_test_scenes.sh
```

## Build

Configure the top-level stack:

```bash
cmake -S . -B build
cmake --build build --parallel 8
```

Build Habitat-Sim first when working subproject-by-subproject:

```bash
cmake -S src/habitat-sim -B build/habitat-sim \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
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

Build-tree defaults resolve automatically against either the source tree or the
local install tree.

Installed run:

```bash
./install/bin/stereoVIOHabitatViewer --logtostderr=1 --log_prefix=0
```

Headless smoke run:

```bash
xvfb-run -a ./install/bin/stereoVIOHabitatViewer \
  --logtostderr=1 --log_prefix=0 --habitat_max_frames=5
```

## Notes

- `src/kimera-vio/params/HabitatA2/SharedParams.yaml` is the source-of-truth
  viewer config.
- the installed `SharedParams.yaml` is rewritten to point at
  `install/habitat-sim`
- the vendored runtime scene defaults to
  `data/scene_datasets/habitat-test-scenes/apartment_1.glb`
- retained upstream docs and examples may still mention EuRoC, ROS, Docker,
  or language bindings; those paths are reference-only in this trimmed tree
