"""Unified Rerun logging. The 2D planner layers are identical in both modes.

All `map/*` layers share grid-index coordinates: cell (gx, gy) covers the unit
square starting at (gx, gy), so its center is drawn at +0.5. For a 3D map they
show the horizontal layer the agent is in, seen from above, and `world/plan/*`
shows the whole plan in the frame of the reconstruction.
"""

from __future__ import annotations

import math
from pathlib import Path as FilePath
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from ..core.candidate import Candidate, Plan
from ..core.mental_map import (
    Cell,
    CellState,
    DoorState,
    EntityType,
    MentalMapState,
    SemanticEntity,
)
from ..nav.astar import Path

COLOR_NAMES = ("red", "green", "blue", "purple", "yellow", "grey", "orange", "cyan", "pink")
_COLORS = np.array(
    [
        [230, 50, 50], [40, 180, 70], [60, 110, 240], [150, 70, 200], [235, 200, 40],
        [130, 130, 130], [240, 130, 30], [40, 200, 220], [240, 60, 150],
    ],
    dtype=np.uint8,
)
# Indexed by CellState; UNKNOWN (-1) wraps to the last row.
_OCCUPANCY = np.array(
    [[255, 255, 255, 255], [0, 0, 0, 255], [255, 176, 0, 255], [64, 64, 64, 255]], dtype=np.uint8
)
_FRONTIER_COLOR = [0, 190, 210]
_TARGET_COLOR = [230, 0, 160]


def colorize(occ: np.ndarray) -> np.ndarray:
    """(W, H) cell states -> (H, W, 4) RGBA, row index = grid y."""
    return _OCCUPANCY[occ.T]


def _centers(cells: Sequence[Cell]) -> np.ndarray:
    cells = np.asarray(cells, dtype=np.float32)
    return cells[:, :2] + 0.5 if len(cells) else np.zeros((0, 2), dtype=np.float32)


class RerunSink:
    def __init__(
        self,
        path: Optional[Union[str, FilePath]] = None,
        spawn: bool = False,
        three_d: bool = False,
        application_id: str = "cube_room_agent",
    ):
        blueprint = self._blueprint(three_d)
        rr.init(application_id, default_blueprint=blueprint)
        if path is not None:
            FilePath(path).parent.mkdir(parents=True, exist_ok=True)
            rr.save(path, default_blueprint=blueprint)
        if spawn:
            rr.spawn(default_blueprint=blueprint)
        self._episode = -1
        self._ticks = 0
        self._trail: List[Tuple[float, ...]] = []
        # The 3D bootstrap logs its first meshes before the episode begins.
        rr.set_time("tick", sequence=0)

    @staticmethod
    def _blueprint(three_d: bool) -> rrb.Blueprint:
        name = "Mental map, layer at the agent's height" if three_d else "Mental map"
        plan = rrb.Spatial2DView(origin="map", name=name)
        log = rrb.TextLogView(origin="diagnostics/policy", name="Decisions")
        plots = rrb.Horizontal(
            rrb.TimeSeriesView(origin="diagnostics/plots", name="Telemetry"),
            rrb.TimeSeriesView(origin="diagnostics/coverage", name="Coverage"),
        )
        side = rrb.Vertical(log, plots)
        if three_d:
            world = rrb.Spatial3DView(origin="world", name="Reconstruction")
            return rrb.Blueprint(
                rrb.Vertical(rrb.Horizontal(world, plan), side, row_shares=[3, 1]),
                collapse_panels=True,
            )
        return rrb.Blueprint(
            rrb.Horizontal(plan, side, column_shares=[3, 2]), collapse_panels=True
        )

    def begin_episode(self, state: MentalMapState) -> None:
        self._episode += 1
        self._trail.clear()
        self._tick(state)
        rr.log("diagnostics/policy", rr.TextLog(f"episode {self._episode} started", level="INFO"))
        self.log_step(state)

    def _tick(self, state: MentalMapState) -> None:
        # `tick` keeps consecutive episodes in one recording from overlapping.
        rr.set_time("tick", sequence=self._ticks)
        rr.set_time("episode_step", sequence=state.step_count)

    def log_step(self, state: MentalMapState) -> None:
        self._ticks += 1
        self._tick(state)
        agent = state.agent
        center = _centers([agent.grid_pos])
        heading = [math.cos(agent.yaw_rad), math.sin(agent.yaw_rad)]
        length = max(1.0, 0.5 / state.cell_size)
        rr.log(
            "map/agent",
            rr.Points2D(center, radii=0.35 * length, colors=[255, 60, 0], draw_order=40),
        )
        rr.log(
            "map/agent/heading",
            rr.Arrows2D(
                origins=center, vectors=[np.multiply(heading, length)], colors=[255, 60, 0],
                draw_order=41,
            ),
        )

    def log_plan(
        self,
        state: MentalMapState,
        plan: Plan,
        choice: Optional[Candidate],
        path: Path,
        reason: str,
    ) -> None:
        self._tick(state)
        layer = state.occ if state.ndim == 2 else state.occ[..., state.agent.grid_pos[2]]
        rr.log("map/occupancy", rr.Image(colorize(layer)))
        self._log_frontiers(state, plan, choice)
        self._log_entities(state)
        if state.ndim == 3:
            self._log_plan_in_world(state, plan, choice, path)

        strips = [_centers([state.agent.grid_pos, *path])] if path else []
        rr.log("map/path", rr.LineStrips2D(strips, colors=_TARGET_COLOR, radii=0.12, draw_order=30))

        held = state.agent.inventory
        holding = "nothing" if held is None else f"{COLOR_NAMES[held[1]]} {held[0].name.lower()}"
        chosen = (
            "no candidate"
            if choice is None
            else f"{choice.kind} at {choice.target_cell} ({choice.interaction_mode.lower()}, "
            f"{choice.path_len} steps)"
        )
        rr.log(
            "diagnostics/policy",
            rr.TextLog(f"[{state.step_count}] {reason} -> {chosen}; holding {holding}"),
        )
        rr.log("diagnostics/plots/candidates", rr.Scalars([len(plan.candidates)]))
        rr.log("diagnostics/plots/path_len", rr.Scalars([len(path)]))
        rr.log(
            "diagnostics/coverage/known_cells",
            rr.Scalars([int((state.occ != CellState.UNKNOWN).sum())]),
        )

    def _log_plan_in_world(
        self, state: MentalMapState, plan: Plan, choice: Optional[Candidate], path: Path
    ) -> None:
        def points(cells: Sequence[Cell]) -> np.ndarray:
            cells = np.asarray(cells, dtype=np.float64).reshape(-1, 3)
            return state.origin_world + cells * state.cell_size

        self._trail.append(state.agent.world_pos)
        rr.log("world/plan/trail", rr.LineStrips3D([self._trail], colors=[255, 60, 0], radii=0.01))
        route = [np.vstack([state.agent.world_pos, points(path)])] if path else []
        rr.log("world/plan/path", rr.LineStrips3D(route, colors=_TARGET_COLOR, radii=0.025))
        rr.log(
            "world/plan/frontiers",
            rr.Points3D(
                points([f.target for f in plan.frontiers]), radii=0.06, colors=_FRONTIER_COLOR
            ),
        )
        target = [choice.target_cell] if choice is not None else []
        rr.log("world/plan/target", rr.Points3D(points(target), radii=0.09, colors=_TARGET_COLOR))
        entities = list(state.iter_entities())
        rr.log(
            "world/plan/entities",
            rr.Points3D(
                [e.world_pos for e in entities],
                radii=0.15,
                colors=_COLORS[[e.color for e in entities]] if entities else None,
                labels=[self._label(e) for e in entities],
            ),
        )

    def _log_frontiers(
        self, state: MentalMapState, plan: Plan, choice: Optional[Candidate]
    ) -> None:
        height = state.agent.grid_pos[2:]  # Empty on a 2D map, which shows every cell.
        cells = [f.cells[(f.cells[:, 2:] == height).all(axis=1)] for f in plan.frontiers]
        points = _centers(np.concatenate(cells) if cells else [])
        rr.log(
            "map/frontiers", rr.Points2D(points, radii=0.2, colors=_FRONTIER_COLOR, draw_order=10)
        )
        targets = [f.target for f in plan.frontiers]
        chosen = [choice is not None and t == choice.target_cell for t in targets]
        rr.log(
            "map/frontiers/targets",
            rr.Points2D(
                _centers(targets),
                radii=0.35,
                colors=np.array(
                    [_TARGET_COLOR if c else _FRONTIER_COLOR for c in chosen], dtype=np.uint8
                ).reshape(-1, 3),
                draw_order=11,
            ),
        )

    def _log_entities(self, state: MentalMapState) -> None:
        entities = list(state.iter_entities())
        rr.log(
            "map/entities",
            rr.Points2D(
                _centers([e.grid_pos for e in entities]),
                radii=0.3 * max(1.0, 0.3 / state.cell_size),
                colors=_COLORS[[e.color for e in entities]] if entities else None,
                labels=[self._label(e) for e in entities],
                draw_order=20,
            ),
        )

    @staticmethod
    def _label(entity: SemanticEntity) -> str:
        label = f"{COLOR_NAMES[entity.color]} {entity.entity_type.name.lower()}"
        if entity.entity_type == EntityType.DOOR:
            label += f" ({DoorState(entity.state).name.lower()})"
        return label

    def log_camera(self, pose: np.ndarray) -> None:
        """3D mode, every step: camera-to-world pose (OpenCV axes, Z-up world)."""
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rr.log("world/camera", rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3]))

    def log_world(
        self,
        intrinsics: Optional[np.ndarray] = None,
        image: Optional[np.ndarray] = None,
        vertices: Optional[np.ndarray] = None,
        triangles: Optional[np.ndarray] = None,
    ) -> None:
        """3D mode, per integration: the fused image, and sometimes the TSDF mesh."""
        if intrinsics is not None and image is not None:
            height, width = image.shape[:2]
            rr.log(
                "world/camera/left",
                rr.Pinhole(
                    image_from_camera=intrinsics, width=width, height=height,
                    image_plane_distance=0.5,
                ),
                rr.Image(image).compress(jpeg_quality=75),
            )
        if vertices is not None and triangles is not None and len(triangles):
            corners = vertices[triangles]
            normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            vertex_normals = np.zeros_like(vertices)
            for i in range(3):
                np.add.at(vertex_normals, triangles[:, i], normals)
            norm = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
            rr.log(
                "world/mesh",
                rr.Mesh3D(
                    vertex_positions=vertices,
                    triangle_indices=triangles,
                    vertex_normals=vertex_normals / np.maximum(norm, 1e-12),
                    albedo_factor=[190, 190, 200],
                    # Walls face the room they enclose, so this keeps the
                    # outside of the building from hiding what is in it.
                    face_rendering=rr.components.MeshFaceRendering.Front,
                ),
            )
