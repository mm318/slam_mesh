# Mental Map Agent

An embodied agent that builds a persistent map from partial egocentric views,
explores with frontiers and A*, and solves key/door/goal tasks. The same planner
and policy run on 2D MiniGrid and, through a live TSDF, on a 3D MiniWorld cube
of rooms that the agent flies through.

## 2D quickstart

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
python -m mental_map_agent.runner --episodes 50
```

Add `--rrd runs/demo.rrd` and open the file with `rerun runs/demo.rrd` to watch
the map, frontiers, path, and decisions.

## 3D

The world is a 2x2x2 cube of rooms. Openings sit at random places on shared
walls, floors, and ceilings, and some rooms may be sealed off. The goal room is
behind a locked door. The seed determines the layout; there is no scene file,
[cube_world.py](src/envs/cube_world.py) builds it.

### Build the 3D bridge

The TSDF, visual-inertial tracking, and stereo depth come from a built checkout
of the companion `slam_mesh` pipeline (its `main` branch), expected next to this
one. Its sources are compiled in place and never modified.

```bash
uv pip install -e ".[sim3d]"
cmake -S cpp -B build/bridge -DPython_EXECUTABLE="$(which python)" \
  -DSLAM_MESH_ROOT=/path/to/slam_mesh
cmake --build build/bridge --parallel 4
```

Use `-DWITH_SLAM=OFF` to build only the TSDF, which needs OpenVDB and the
VDBFusion sources but no tracking or GPU runtime.

### Export the depth model

Needed for `--live` only. Depth runs on half-size images, so it needs its own
export of the companion's Fast-FoundationStereo checkpoint:

```bash
uv venv build/export-venv && source build/export-venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -r /path/to/slam_mesh/scripts/export-requirements.txt
python /path/to/slam_mesh/scripts/export_ffs_onnx.py --device cpu \
  --checkpoint /path/to/checkpoint.pth \
  --width 320 --height 256 --max-disp 96 --output build/depth/320x256
```

### Run

```bash
# Exact pose and depth from the simulator (Mode 3A)
python -m mental_map_agent.runner --backend miniworld --episodes 5 --rrd runs/3d.rrd

# Basalt poses and Fast-FoundationStereo depth on the AMD GPU (Mode 3B)
python -m mental_map_agent.runner --backend miniworld --episodes 1 --live --rrd runs/live.rrd
```

The first `--live` run compiles the depth model for the GPU, which takes about
five minutes; later runs load it from `build/migraphx-cache`.

## Learned policy

```bash
uv pip install -e ".[learn]" --extra-index-url https://download.pytorch.org/whl/cpu
python -m mental_map_agent.train --out runs/ppo
python -m mental_map_agent.train --out runs/ppo_jepa --jepa 0.5
python -m mental_map_agent.train --evaluate runs/ppo/model.pt runs/ppo_jepa/model.pt

# 3D: which frontier to explore next
python -m mental_map_agent.train_explorer --out runs/explorer            # --resume continues
python -m mental_map_agent.train_explorer --evaluate runs/explorer/model.pt --tsdf
python -m mental_map_agent.runner --backend miniworld --policy models/pick_393216.pt  # trained weights
```

Settings live in [config/](config). See [AGENTS.md](AGENTS.md) for the design
contracts and verification steps.
