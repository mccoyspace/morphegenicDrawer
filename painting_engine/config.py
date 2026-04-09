from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Faction = Literal["order", "chaos", "neutral"]
Mode = Literal["adversarial", "collaborative"]


@dataclass(frozen=True)
class EngineConfig:
    width_mm: int = 2500
    height_mm: int = 2500
    px_per_mm: float = 1.0
    brush_width_mm: float = 2.0
    stroke_intensity: float = 0.34

    turns: int = 160
    proposals_per_agent: int = 7
    commits_per_turn: int = 2

    min_points_per_stroke: int = 14
    max_points_per_stroke: int = 72
    min_step_mm: float = 2.0
    max_step_mm: float = 6.0

    influence_cell_mm: int = 125
    order_chaos_bias: float = 0.5
    mode: Mode = "adversarial"
    zone_count: int = 0
    zone_relax_iterations: int = 0
    zone_blend: float = 0.0

    seed: int = 42
    output_dir: Path = Path("output")


@dataclass(frozen=True)
class GCodeConfig:
    safe_z_mm: float = 5.0
    paint_z_mm: float = 0.0
    travel_rate_mm_min: int = 2400
    paint_rate_mm_min: int = 1200
    plunge_rate_mm_min: int = 600
    invert_y: bool = True
    min_point_spacing_mm: float = 0.6
