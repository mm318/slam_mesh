"""The Phase 1 loop as a semi-MDP: one step = one candidate, run to its interrupt."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from .policy.encoding import (
    CANDIDATE_FEATURES,
    MAP_CHANNELS,
    MAP_SIZE,
    MAX_CANDIDATES,
    OptionFilter,
    encode_candidates,
    encode_map,
)
from .runner import AgentLoop


class MacroStepEnv(gym.Env):
    """`step(i)` commits candidate `i` and runs primitives until the next replan."""

    metadata = {"render_modes": []}

    def __init__(self, loop: AgentLoop, step_penalty: float = 0.002):
        self.loop = loop
        self._filter = OptionFilter()
        self.step_penalty = step_penalty
        self.action_space = gym.spaces.Discrete(MAX_CANDIDATES)
        self.observation_space = gym.spaces.Dict(
            {
                "map": gym.spaces.Box(0, 1, (MAP_CHANNELS, MAP_SIZE, MAP_SIZE), np.float32),
                "candidates": gym.spaces.Box(
                    -np.inf, np.inf, (MAX_CANDIDATES, CANDIDATE_FEATURES), np.float32
                ),
                "mask": gym.spaces.Box(0, 1, (MAX_CANDIDATES,), bool),
            }
        )

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)
        self.loop.reset(seed)
        self._filter.reset()
        self._steps = 0
        self._replan()
        return self._observation(), {}

    def _replan(self) -> None:
        self._reason = self.loop.replan_reason() or "macro_step"
        self._plan = self.loop.plan()
        self._options = self._filter(self.loop.state, self._plan.candidates)

    def _observation(self) -> Dict[str, np.ndarray]:
        features, mask = encode_candidates(self.loop.state, self._options)
        return {"map": encode_map(self.loop.state), "candidates": features, "mask": mask}

    def step(self, action: int):
        self.loop.commit(self._plan, self._options[int(action)], self._reason)
        elapsed, success, terminated, truncated = 0, False, False, False
        while True:
            outcome = self.loop.act()
            elapsed += 1
            terminated, truncated = outcome.terminated, outcome.truncated
            if terminated or truncated:
                success = terminated and outcome.reward > 0
                break
            reason = self.loop.replan_reason()
            if reason is not None:
                self._reason = reason
                self._plan = self.loop.plan()
                self._options = self._filter(self.loop.state, self._plan.candidates)
                # Nothing reachable is left to do: the episode has failed.
                terminated = not self._options
                break

        self._steps += elapsed
        reward = float(success) - self.step_penalty * elapsed
        info = {"success": success, "primitive_steps": self._steps}
        return self._observation(), reward, terminated, truncated, info
