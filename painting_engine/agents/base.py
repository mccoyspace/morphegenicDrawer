from __future__ import annotations

import math
from abc import ABC, abstractmethod

from ..config import EngineConfig, Faction
from ..geometry import clamp
from ..randomness import RandomLike
from ..state import CanvasState
from ..types import Point, Stroke


class BaseAgent(ABC):
    def __init__(self, name: str, faction: Faction, config: EngineConfig) -> None:
        self.name = name
        self.faction = faction
        self.config = config

    @abstractmethod
    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        raise NotImplementedError

    def phase_weight(self, phase: str, turn: int, total_turns: int) -> float:
        return 1.0

    def _bounded_step(self, point: Point, direction: Point, step_mm: float) -> Point:
        nx = point[0] + direction[0] * step_mm
        ny = point[1] + direction[1] * step_mm
        return (
            clamp(nx, 0.0, self.config.width_mm - 1.0),
            clamp(ny, 0.0, self.config.height_mm - 1.0),
        )

    def _random_step(self, rng: RandomLike) -> float:
        return rng.uniform(self.config.min_step_mm, self.config.max_step_mm)

    def _point_count(self, rng: RandomLike) -> int:
        return rng.randint(self.config.min_points_per_stroke, self.config.max_points_per_stroke)

    def _stroke_width(self, rng: RandomLike, lo_scale: float, hi_scale: float) -> float:
        return self.config.brush_width_mm * rng.uniform(lo_scale, hi_scale)

    def _stroke_intensity(self, rng: RandomLike, lo_scale: float, hi_scale: float) -> float:
        return self.config.stroke_intensity * rng.uniform(lo_scale, hi_scale)

    def _unit_from_angle(self, radians: float) -> Point:
        return (math.cos(radians), math.sin(radians))

    def _control_profile(self, state: CanvasState, point: Point) -> dict[str, float]:
        return state.sample_control_profile(point)
