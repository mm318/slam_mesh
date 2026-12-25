"""Navigation settings shared by both backends; only the values differ."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Union

import yaml


@dataclass(frozen=True)
class NavConfig:
    connectivity: int = 4

    # Footprint. `inflate_radius` marks comfortable space and defines frontiers;
    # planning may squeeze down to `min_passable_radius` at `band_penalty` per
    # cell so inflation can never seal a doorway the agent physically fits.
    inflate_radius: int = 0
    min_passable_radius: int = 0
    soft_radius: int = 0
    soft_weight: float = 0.0
    band_penalty: float = 5.0

    min_frontier_size: int = 1
    # When no frontier is reachable, offer vantage points on blocked ones and on
    # opened doors: with noisy depth, looking again may clear a false obstacle.
    approach_unreachable: bool = False
    blacklist_radius: float = 0.0
    blacklist_ttl: int = 50

    # Interactions happen from a cell this far (in cells) from the target. The
    # 2D value of 1 is exactly the 4-neighborhood.
    interaction_min_cells: float = 1.0
    interaction_max_cells: float = 1.0
    # Free clearance needed around a drop location (0 = the single-cell rules).
    drop_radius: int = 0
    # Space each KEY/BALL/BOX occupies (0 = its own cell).
    entity_radius: int = 0
    # Entity sightings this close to a known one are the same object.
    entity_tolerance: float = 0.0

    max_interaction_attempts: int = 3
    # Hold still after interacting until perception has caught up with it.
    interaction_settle_steps: int = 0
    # Look around this long when nothing is reachable before giving up.
    rescan_steps: int = 4
    # Refresh the plan at this period even without an interrupt (0 = never).
    replan_period_steps: int = 0

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "NavConfig":
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown navigation settings: {sorted(unknown)}")
        return cls(**values)


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    with open(path) as stream:
        return yaml.safe_load(stream) or {}
