# Local Build And Run Notes

This note records the exact path used in this checkout to get Habitat-Sim
built from source and the interactive C++ viewer running.

It is focused on:

- building with `uv`
- running from an editable/development checkout
- downloading the `habitat-test-scenes` dataset used in the README
- downloading the example objects pack expected by the viewer

## Prerequisites

These steps assume:

- Linux
- `uv` is installed
- `cmake`, `gcc`, and `g++` are available
- `curl` and `unzip` are available
- network access is available

For a headless machine, `xvfb-run` is also useful for verifying the viewer.

## 1. Create a Python 3.12 environment with `uv`

```bash
uv --cache-dir .uv-cache venv --python 3.12 .venv
```

Install the Python-side build/runtime dependencies:

```bash
uv --cache-dir .uv-cache pip install --python .venv/bin/python \
  scikit-build-core pybind11 -r requirements.txt
```

## 2. Make sure `src/deps` is populated

In a normal checkout, use:

```bash
git submodule update --init --recursive
```

In this workspace, the submodule command could not update `.git/config`, so the
dependency repos under `src/deps/` were cloned directly at the pinned commits
instead.

If `src/deps/corrade`, `src/deps/magnum`, and the other dependency directories
are empty, the build will fail during CMake configure.

## 3. Build and install Habitat-Sim in editable mode

```bash
uv --cache-dir .uv-cache pip install --python .venv/bin/python -e . --no-build-isolation
```

This produces:

- the Python package in the local virtual environment
- the editable build tree under `build/cp312-cp312-linux_x86_64/`
- the convenience symlink `./build/viewer`

Quick verification:

```bash
./.venv/bin/python -c "import habitat_sim; print(habitat_sim.__file__)"
ls -l build/viewer
```

## 4. Download the README test scene dataset

The README interactive test scene is:

```text
data/scene_datasets/habitat-test-scenes/skokloster-castle.glb
```

I downloaded the dataset archive manually:

```bash
mkdir -p data/scene_datasets
curl -L https://dl.fbaipublicfiles.com/habitat/habitat-test-scenes.zip -o /tmp/habitat-test-scenes.zip
unzip -q -o /tmp/habitat-test-scenes.zip -d data/scene_datasets
```

The zip expands with a top-level `data/` folder, so I normalized it into the
paths Habitat-Sim expects:

```bash
mv data/scene_datasets/data/scene_datasets/habitat-test-scenes data/scene_datasets/
mv data/scene_datasets/data/datasets data/
```

After that, the important files are:

```text
data/scene_datasets/habitat-test-scenes/skokloster-castle.glb
data/scene_datasets/habitat-test-scenes/van-gogh-room.glb
data/scene_datasets/habitat-test-scenes/apartment_1.glb
```

## 5. Download the example objects pack

The viewer tries to load object templates from:

```text
data/objects/example_objects
```

I downloaded and normalized that pack as follows:

```bash
mkdir -p data/objects
curl -L https://dl.fbaipublicfiles.com/habitat/objects_v0.2.zip -o /tmp/objects_v0.2.zip
unzip -q -o /tmp/objects_v0.2.zip -d data/objects
mkdir -p data/objects/example_objects
find data/objects -maxdepth 1 -type f ! -name '.DS_Store' -exec mv -t data/objects/example_objects {} +
```

After that, files such as these should exist:

```text
data/objects/example_objects/chefcan.glb
data/objects/example_objects/chefcan.object_config.json
data/objects/example_objects/banana.glb
data/objects/example_objects/skillet.glb
```

## 6. Run the viewer

With a real display attached:

```bash
./build/viewer data/scene_datasets/habitat-test-scenes/skokloster-castle.glb
```

On a headless machine, use:

```bash
xvfb-run -a ./build/viewer data/scene_datasets/habitat-test-scenes/skokloster-castle.glb
```

### Stereo RGB run

The viewer also supports a stereo RGB mode that renders two pinhole RGB
cameras side-by-side with a fixed 10 cm baseline:

```bash
./build/viewer --stereo-rgb data/scene_datasets/habitat-test-scenes/skokloster-castle.glb
```

Headless:

```bash
xvfb-run -a ./build/viewer --stereo-rgb data/scene_datasets/habitat-test-scenes/skokloster-castle.glb
```

## 7. Expected warnings

For `habitat-test-scenes`, this warning is expected:

- semantic scene descriptor files such as `skokloster-castle.scn` are missing

That dataset does not ship semantic annotations, so the viewer still loads and
runs, but semantic loading warnings appear at startup.

## 8. Useful controls

- `W` / `A` / `S` / `D`: move forward / left / backward / right
- `Z` / `X`: move down / up
- arrow keys: look left / right / up / down
- left mouse drag in `LOOK` mode: turn and look
- `m`: toggle mouse mode
- `h`: print the full help text

## 9. Rebuild after viewer changes

For a small C++ viewer-only change, rebuilding just the viewer target is
enough:

```bash
cmake --build build/cp312-cp312-linux_x86_64 --target viewer -j"$(nproc)"
```
