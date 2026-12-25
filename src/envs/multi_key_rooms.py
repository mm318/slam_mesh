"""Randomized multi-room, multi-key MiniGrid layouts for the learned policy.

Rooms form a random spanning tree. Some tree edges are locked; each key lies in
a room discovered before its door, so every layout is solvable. Distractor keys
and dead-end rooms make the exploration order matter.
"""

from __future__ import annotations

from typing import Any, List, Tuple

from minigrid.core.constants import COLOR_NAMES
from minigrid.core.mission import MissionSpace
from minigrid.core.roomgrid import RoomGrid
from minigrid.core.world_object import Goal

# Door index -> neighbor offset, matching RoomGrid (0=E, 1=S, 2=W, 3=N).
_NEIGHBORS = ((1, 0), (0, 1), (-1, 0), (0, -1))


class MultiKeyRoomsEnv(RoomGrid):
    def __init__(
        self,
        rows: int = 3,
        cols: int = 3,
        room_size: int = 6,
        max_locked: int = 2,
        max_distractor_keys: int = 1,
        max_steps: int = 400,
        **kwargs: Any,
    ):
        self.max_locked = max_locked
        self.max_distractor_keys = max_distractor_keys
        super().__init__(
            mission_space=MissionSpace(mission_func=lambda: "get to the goal"),
            room_size=room_size,
            num_rows=rows,
            num_cols=cols,
            max_steps=max_steps,
            **kwargs,
        )

    def _gen_grid(self, width: int, height: int) -> None:
        super()._gen_grid(width, height)
        self.mission = "get to the goal"
        start = (self._rand_int(0, self.num_cols), self._rand_int(0, self.num_rows))
        rooms, edges = self._spanning_tree(start)

        colors = self._rand_subset(COLOR_NAMES, len(COLOR_NAMES))
        locked = self._rand_subset(range(len(edges)), self._rand_int(0, self.max_locked + 1))
        for index, (parent, door) in enumerate(edges):
            is_locked = index in locked
            color = colors.pop() if is_locked else self._rand_elem(COLOR_NAMES)
            self.add_door(*parent, door_idx=door, color=color, locked=is_locked)
            if is_locked:
                # rooms[: index + 1] were all discovered before this edge's child.
                self.add_object(*rooms[self._rand_int(0, index + 1)], "key", color)
        for _ in range(self._rand_int(0, self.max_distractor_keys + 1)):
            self.add_object(*self._rand_elem(rooms), "key", colors.pop())

        self.place_in_room(*self._rand_elem(rooms[1:]), Goal())
        self.place_agent(*start)

    def _spanning_tree(
        self, start: Tuple[int, int]
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[Tuple[int, int], int]]]:
        """Random tree: rooms in discovery order, and the edge finding each."""
        rooms, edges = [start], []
        while len(rooms) < self.num_cols * self.num_rows:
            options = [
                (room, door, (room[0] + dx, room[1] + dy))
                for room in rooms
                for door, (dx, dy) in enumerate(_NEIGHBORS)
                if 0 <= room[0] + dx < self.num_cols
                and 0 <= room[1] + dy < self.num_rows
                and (room[0] + dx, room[1] + dy) not in rooms
            ]
            room, door, child = self._rand_elem(options)
            rooms.append(child)
            edges.append((room, door))
        return rooms, edges
