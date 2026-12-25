"""The swappable decision interface."""

from __future__ import annotations

from typing import List, Optional, Protocol

from ..core.candidate import Candidate
from ..core.mental_map import MentalMapState


class DecisionPolicy(Protocol):
    def reset(self) -> None:
        """Forget anything carried over from the previous episode."""
        ...

    def select(
        self, map_state: MentalMapState, candidates: List[Candidate]
    ) -> Optional[Candidate]:
        """Choose one of `candidates`, or None if none is worth doing."""
        ...
