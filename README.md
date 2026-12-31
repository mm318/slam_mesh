# Cube Room Agent

An embodied agent that builds a persistent map from partial egocentric views,
explores with frontiers and A*, and solves key/door/goal tasks. The same planner
runs on 2D MiniGrid and, through a live TSDF, on a 3D MiniWorld cube of rooms that
the agent flies through.

These steps start from an empty Ubuntu 26.04 machine. Only step 5 needs a GPU.

## 1. Install the tools

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  build-essential cmake git libboost-iostreams-dev libeigen3-dev libopenvdb-dev \
  libtbb-dev libegl1 libgl1 libglu1-mesa python3-dev
```

## 2. Fetch

```bash
git clone --single-branch --branch agent-training --recurse-submodules \
  https://github.com/mm318/slam_mesh.git cube-room-agent
cd cube-room-agent
```

The submodule `slam_mesh/` is the companion reconstruction pipeline, the `main`
branch of the same repository. If the folder is empty, run
`git submodule update --init`.

## 3. Build

This uses Ubuntu's own Python, 3.14. The bridge works only with the Python version
it was built for. After changing the version in `.venv`, rebuild it with `--fresh`
added to `cmake -S cpp`, or CMake mixes the settings of both versions.

```bash
uv venv --python /usr/bin/python3 .venv
source .venv/bin/activate
uv pip install -e ".[dev,sim3d,learn]" --extra-index-url https://download.pytorch.org/whl/cpu

cmake -S slam_mesh -B slam_mesh/build
cmake --build slam_mesh/build --target vdbfusion_source
cmake -S cpp -B build/bridge -DWITH_SLAM=OFF
cmake --build build/bridge --parallel 4

pytest tests
```

## 4. Run

```bash
# 2D: the MiniGrid benchmark
python -m cube_room_agent.runner --episodes 50

# 3D: exact pose and depth from the simulator, with the trained policy
python -m cube_room_agent.runner --backend miniworld --episodes 1 --groundtruth \
  --policy models/decide_356352.pt --rrd runs/3d.rrd
```

Open the recording with `rerun runs/3d.rrd` to watch the map, frontiers, path, and
decisions. Without `--groundtruth`, 3D runs use live SLAM, which needs step 5. Without
`--policy` hand-written rules make the decisions instead; the network has so far not
beaten them. The seed (`--seed`) determines the rooms, doors, and objects; there is no
scene file, [cube_world.py](src/envs/cube_world.py) builds them.

## 5. Run with live SLAM

Basalt tracks the pose and Fast-FoundationStereo estimates depth, on an AMD GPU
with [ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) 7.14.1
in `/opt/rocm`. Add both to the build:

```bash
sudo apt-get install -y --no-install-recommends \
  libfmt-dev libonnxruntime-dev libopencv-dev libyaml-cpp-dev nlohmann-json3-dev patchelf
python slam_mesh/scripts/install_amd_runtime.py
cmake --build slam_mesh/build --target basalt_ep --parallel 4
cmake -S cpp -B build/bridge -DWITH_SLAM=ON
cmake --build build/bridge --parallel 4
```

Download the checkpoint `23-36-37/model_best_bp2_serialize.pth` from the
[upstream models](https://github.com/NVlabs/Fast-FoundationStereo#weights-and-trade-off)
and export it for half-size images:

```bash
uv venv --python /usr/bin/python3 build/export-venv
uv pip install --python build/export-venv torch torchvision \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python build/export-venv -r slam_mesh/scripts/export-requirements.txt
build/export-venv/bin/python slam_mesh/scripts/export_ffs_onnx.py --device cpu \
  --checkpoint /path/to/model_best_bp2_serialize.pth \
  --width 320 --height 256 --max-disp 96 --output build/depth/320x256
```

Then fly. The first run compiles the depth model for the GPU, which takes a few
minutes:

```bash
python -m cube_room_agent.runner --backend miniworld --episodes 1 \
  --policy models/decide_356352.pt --rrd runs/live.rrd
```

## 6. Train

```bash
# 3D: every decision of the agent. Takes about 9 hours on 8 cores; --resume continues.
python -m cube_room_agent.train_explorer --out runs/explorer
python -m cube_room_agent.train_explorer --evaluate runs/explorer/model.pt --tsdf

# 2D
python -m cube_room_agent.train --out runs/ppo
python -m cube_room_agent.train --evaluate runs/ppo/model.pt
```

Settings live in [config/](config). See [AGENTS.md](AGENTS.md) for the design
contracts, verification steps, and results.
