# Agent guide

[README.md](README.md) covers setup and the shortest run path. This file holds the
contracts the code relies on and how to verify changes. Defaults live in
[config/](config), not here.

## Layers

| Layer | Path | May read |
| --- | --- | --- |
| Mental map, candidates | `src/core/` | `MentalMapState` only |
| Planning, frontiers, control | `src/nav/` | `MentalMapState` only |
| Decisions | `src/policy/` | `MentalMapState` and candidates |
| Perception and actuation | `src/adapters/` | one environment's sensors |
| Environments | `src/envs/` | simulator |
| Loop, benchmark, training | `src/runner.py`, `src/macro_env.py`, `src/train*.py` | all of the above |
| 3D bridge | `cpp/` | the `slam_mesh/` submodule's sources, read-only |

`core`, `nav`, and `policy` never import an environment, adapter, or simulator;
`tests/test_heuristic_e2e.py` enforces this. Success, collisions, and reward are
for the harness. Never feed them, or any simulator state outside the current
view, into the map or a policy.

## Contracts to preserve

### Map

- `occ[x, y]` (2D) or `occ[x, y, z]` (3D) holds `CellState`, and a cell has as many
  indices as the map has axes. Core, navigation, and policy code must work for
  both; each learned policy is for one of them. Cell centers sit at
  `origin_world + index * cell_size`.
  The map grows on demand, which can renumber every cell, so convert with
  `world_to_grid`/`grid_to_world` and never cache an index across a step
  (`AgentLoop._follow_growth` renumbers its own). It must grow before free space
  reaches its edge: no frontier exists there, and objects beyond it are dropped.
- Keys, balls, and boxes block paths even where `occ` says FREE. Use
  `occupied_by_entities` before planning.
- MiniGrid draws the carried object on the agent's own tile. That tile is not a
  sighting.
- `objective` comes from the mission text. It is set when the task is to pick up
  an object instead of reaching a goal tile.

- `unidentified` lists places where the detector saw something it could not name.
  Space can be fully mapped by views that only clipped an object, so exploration
  is not over while any remain.

### Planning loop

- `AgentLoop.replan_reason` is the only place that ends a target. The heuristic
  runner and the learned policy's `MacroStepEnv` share the loop unchanged.
- A periodic replan that picks the same target must not reset patience or stuck
  detection (`tests/test_agent_loop.py`).
- Two radii: `inflate_radius` defines comfortable space and frontiers;
  `min_passable_radius` is what the body fits through, at a price per cell. Do not
  merge them, or inflation seals doorways.
- 3D plans are made on a crop around the known cells; `Plan.offset` converts back.
  Candidates, frontiers, and paths leave the generator in map cells.
- When no comfortable frontier is reachable, `CandidateGenerator` offers, in order:
  doors this agent opened that are impassable again, unidentified sightings, narrow
  frontiers the body still fits through, then blocked frontiers, viewed from where
  the cheapest route meets the thinnest barrier. Without the first, a phantom that
  reseals a doorway leaves nothing on the map to go back to. A doorway counts as
  passable if any cell within the body's radius of its center can be reached: the
  center itself may be too close to the frame, and taking that for a seal hides
  everything further down this list.
- With no candidate at all the agent scans for `rescan_steps` before reporting a
  deadlock. In 3D this must outlast transient depth artifacts.
- An interaction or arrival that achieves nothing counts as an attempt; repeated
  ones blacklist the target, so the next try comes from elsewhere. Holding still
  after an interaction is not a livelock.
- A solid goal is approached as closely as possible, not from interaction range:
  its known position is only the side seen so far.
- `flood_fill` settles cost buckets of width 1, which is exact only because every
  step costs at least 1. Keep soft costs nonnegative.

### 3D

- `CubeWorld` builds a 3x3x3 cube of cells from the seed and merges some of them into
  longer rooms. Locked doors split the rooms into regions that form a tree: door `i`
  leads into region `i + 1`, and its key lies in a region that opens earlier. The
  start is in region 0 and the goal in another one, so some of the doors may be a
  detour. Everything the agent needs can always be reached, in some order.
- Decoy doors have no key and may sit in an outer wall, and decoy keys fit no door.
  Nothing marks either as useless, and nothing in the map or a policy may: the agent
  can only find out by exploring.
- Every door has its own color. Opening it uses up its key, which leaves the hand free
  for the next one.
- Objects and the agent can be at any height, so nothing may assume a floor. The
  map's origin is the first camera pose, and the detector goes by size and shape.
- Body motion is x/y/z plus yaw; pitch belongs to the camera, which cannot look
  straight up or down. Interaction poses must respect
  `interaction_max_elevation_deg`.
- One simulation clock in int64 nanoseconds: 200 Hz IMU, 20 Hz stereo and
  control. Slow inference slows the simulation; it never skips intervals.
- The runner uses live SLAM (3B) by default: Basalt and Fast-FoundationStereo.
  `--groundtruth` (3A) takes pose and depth from the simulator, as training and the
  tests always do. Never fall back from one to the other, or from the GPU to the
  CPU, without being asked.
- The depth network sees half-size images (`depth_model_size`); Basalt sees full
  ones. Export with `--max-disp` scaled like the width, so the nearest measurable
  depth stays the same. `ReducedStereo` scales evenly and enlarges depth without
  blending, which would invent surfaces between an edge and its background.
- Small images make the network pave over a hatch seen at a shallow angle, which
  hides the only way on; up to 512x384 it still does. `images_agree` therefore
  drops depths that the full images contradict, leaving the space unknown and
  worth another look. It only ever removes depth.
- Basalt is never initialized from ground truth. `CubeWorld` reports
  collisions for evaluation only.
- Poses that fail the health check are never fused. They may steer the agent for
  `coast_steps`; after that `localized` is false, and the loop only looks around in
  place until tracking returns. Never drive on a stale pose. Only the pitch stays
  current, from gravity: the camera must leave a blank ceiling or floor, which
  turning alone does not do.
- After an interaction the agent holds still while forced integrations carve the
  removed key or door out of the TSDF.
- An entity is removed only after it is missing from views that should show it,
  within the range at which the detector can see it.
- A colored door panel means LOCKED. The detector has no other cue.
- `_HUES` keeps the eight colors apart with gaps between their ranges. Check
  `test_nothing_is_mistaken_for_an_object_of_another_color` after adding one.
- A key seen edge-on, or pointing at the camera so that only its tip shows, is left
  unidentified. The second look that this triggers settles it, if it comes from
  elsewhere: `full_views` counts places, not frames. A key that the agent put down
  itself is remembered where the gripper left it, recognized or not.
- Slivers at the border of the image mix in the background's depth and can seem metres
  long. `max_size_m` drops them, or a phantom door results.
- Objects of one color can overlap in the image, such as a key in front of its
  door. The detector splits blobs where depth jumps; keep it that way, or the two
  merge into one large door centered between them.
- A clipped or partly hidden object is evidence that something is there, never that
  a known object is gone.
- A ray that ends beyond `depth_range` has no surface worth mapping, but the way to
  it is empty: it clears space up to `carve_range`. Dropping such rays leaves an
  opened door on the map whenever the wall behind it is out of range, and the agent
  then explores everything else before it tries the doorway again.

### Exploration score

- `HeuristicPolicy.utility` is `gain**alpha / (path + turn + epsilon)`. In 3D the
  gain is `unseen_volume`, unknown space in view from the frontier; without
  `view_range_cells`, as in 2D, it is the frontier's size.
- Steps vary far more between seeds than between scores. Compare on the same
  seeds, tune and test on different ones, and expect to need about 100. In the former
  world of eight rooms, on seeds 100-123, 200-223, and 600-651, against 1716 steps for size and distance alone,
  this score took 1574 (difference 143, standard error 44) and always taking the
  nearest frontier 1628 (89, 45).

### Learned policy, 2D

- Reward is the terminal reward minus 0.002 per primitive step, with
  `gamma = 1` per macro step. Discounting per decision distorts the trade-off
  between few long moves and many short ones.
- `OptionFilter` hides an object that was just put down until the map or a door
  changes. Training and inference must share it; the scorer itself is memoryless.
- Evaluation seeds start at 1,000,000,000 and are never trained on.

### Learned decisions, 3D

- `LearnedExplorer` ranks everything on offer with one network: the goal, doors,
  keys, putting a key down, and frontiers. It learns a correction to the log scores
  that `shortlist` gives the choices of the rules. Untrained it makes the rules'
  choices, and a test holds it to that. No kind of option is decided outside of it.
- The network has no memory, so `CommittedExplorer` keeps it from going in circles. The
  rules get the same guard: `LearnedExplorer` inherits it and overrides only `decide`,
  so a change to the guard changes both. It needs no torch. 2D does without it.
- With the guard, a choice stands until the map has grown by `NEWS` cells, an object came
  or went, or the agent has come no closer to it for `PATIENCE` steps. One that came to
  nothing, or a key that was put down, waits until every other option on offer was tried
  as often. Without these rules trained policies returned to the same useless frontier
  forever. Sampling hides that in training, so judge the greedy policy.
- `drop_radius` keeps keys out of doorways and far enough from any opening for the body
  to pass between the key and the wall. A key too close seals the room behind, which
  then looks finished. Where nothing is that roomy, the roomiest place has to do.
- `models/decide_356352.pt`, the average of the weights saved between 311k and 352k
  decisions, is no better than the rules. With `--tsdf`, on seeds
  1000000060-1000000119, it took 8596 steps against 8182 for the guarded rules
  (difference +413, standard error 492) and solved 58 of 60 against 59, without
  collisions. The 60 seeds before those, flown before the last fixes to the detector
  and the guard, gave +311 (522). Ray-cast, these gave -516 (514), and the 64 tuning
  seeds on which it was chosen -1150 (400). Both sets of seeds are used up: compare the
  next policy on later ones.
- Average the last snapshots: single ones vary a lot.
- Compare with `heuristic, guarded`, which is also what the runner flies in 3D without
  `--policy`. The plain rules, `heuristic`, can swap two useless keys forever, which
  says nothing about training.
- It trains on `RayCastAdapter`, which replaces only rendering and the TSDF and
  runs several times faster. The two must rank policies alike: in the former world, on
  the seeds under "Exploration score", their step counts correlated at 0.80-0.85 and
  the three scores came out in the same order, 4-6% faster overall. Recheck that after
  changing either. Report results from the TSDF pipeline (`--tsdf`), not from the
  ray-cast one.
- The critic also sees `RayCastAdapter.shortest_finish`, which is ground truth.
  It exists only in training; nothing that makes a decision may read it.
- `--jepa WEIGHT` adds `Foresight`, an auxiliary loss that predicts how the map's
  latent changes by the next decision. It lives outside `ExplorerNet`, so
  checkpoints of both variants load alike and start from the same weights for a
  given seed.
- Tune on seeds from 1000100000 and keep those from 1000000000, the default of
  `--evaluate`, for the final comparison.

### Companion pipeline

- `slam_mesh/` is a submodule: the `main` branch of this same repository, at a
  pinned commit. Do not edit it here; change `main`, then run
  `git submodule update --remote slam_mesh`, rebuild, rerun the 3D tests, and
  commit the new pin. Its URL is relative, so it is fetched the way this
  repository was.
- `cpp/` compiles its `src/runtime` sources in place. Of its superbuild only the
  targets `vdbfusion_source` and `basalt_ep` are needed, never Habitat or OGRE.
  Both land in its ignored `build/` and `install/` folders.
- `-DSLAM_MESH_ROOT=` builds against another built checkout. The setting stays in
  `build/bridge` until changed.
- MIGraphX caches go to `build/migraphx-cache` in this repository.

## Verification

```bash
pytest tests                                                   # everything
pytest tests --ignore tests/test_miniworld.py --ignore tests/test_depth_artifacts.py
```

The 3D tests need the bridge and headless EGL, and skip without them. The files
are independent, so they can run at the same time.

Benchmarks (phase gates):

```bash
python -m cube_room_agent.runner --episodes 50                          # 2D
python -m cube_room_agent.runner --backend miniworld --seed 10 --episodes 8 --groundtruth  # 3A
python -m cube_room_agent.runner --backend miniworld --seed 2 --episodes 1  # 3B
```

- 2D: at least 98% success per environment, no oscillations, mean replan < 5 ms.
- 3A: success with zero collisions. Replans slow down as the map grows, to 80 ms on
  average in the largest ones measured; in the small worlds of the tests the mean must
  stay below 25 ms.
- 3B: an episode takes about twice as long as real time, because the simulation
  waits for each depth frame. Check `tracking_lost_steps` as well as success.

Measure latency on an idle machine. For changes to perception or viewing, record
with `--rrd` and inspect the map, path, and mesh in Rerun; a passing episode does
not show that they line up.
