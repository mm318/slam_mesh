"""Boundary between a simulator (or robot) and the mental map."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol

from ..core.mental_map import MentalMapState


@dataclass(frozen=True)
class StepOutcome:
    """Episode bookkeeping for the evaluation harness, not for the policy."""

    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False


class EnvMapAdapter(Protocol):
    state: MentalMapState
    # False while `state.agent` is stale because the pose source lost track.
    localized: bool

    def reset(self, seed: Optional[int] = None) -> MentalMapState:
        """Start an episode and fuse the first observation into a fresh map."""
        ...

    def step(self, action: Any) -> StepOutcome:
        """Execute one primitive action and fuse the resulting observation."""
        ...

    def close(self) -> None: ...
