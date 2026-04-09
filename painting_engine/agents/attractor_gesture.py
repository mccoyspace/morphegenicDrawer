from __future__ import annotations

import math

from ..config import EngineConfig, Faction
from ..randomness import RandomLike
from ..state import CanvasState
from ..types import Point, Stroke
from .base import BaseAgent


class AttractorGestureAgent(BaseAgent):
    """Long-form gestural paths derived from strange-attractor dynamics."""

    def __init__(self, name: str, faction: Faction, config: EngineConfig) -> None:
        super().__init__(name=name, faction=faction, config=config)

    _PRESETS = (
        (-1.40, 1.56, 1.40, -1.58),
        (1.72, -1.37, -0.98, -0.55),
        (1.47, -1.74, 1.56, 1.22),
        (-1.62, 1.14, 0.67, -1.66),
        (1.34, 1.74, -1.02, 1.28),
    )

    def phase_weight(self, phase: str, turn: int, total_turns: int) -> float:
        weights = {
            "seed": 0.28,
            "grow": 0.56,
            "disrupt": 1.00,
            "resolve": 0.84,
        }
        return weights.get(phase, 0.68)

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        proposals: list[Stroke] = []
        for _ in range(max(1, count)):
            stroke = self._make_stroke(state, rng)
            if stroke is not None:
                proposals.append(stroke)
        return proposals

    def _make_stroke(self, state: CanvasState, rng: RandomLike) -> Stroke | None:
        raw = self._trace_attractor(rng, n_points=rng.randint(160, 460))
        if len(raw) < 12:
            return None

        min_x = min(p[0] for p in raw)
        max_x = max(p[0] for p in raw)
        min_y = min(p[1] for p in raw)
        max_y = max(p[1] for p in raw)
        span_x = max(1e-6, max_x - min_x)
        span_y = max(1e-6, max_y - min_y)

        seed = state.choose_seed_point(rng, faction="chaos")
        controls = self._control_profile(state, seed)
        form_discipline = max(
            0.0,
            0.38 * controls["continuity"]
            + 0.28 * controls["openness"]
            + 0.18 * controls["anchoring"]
            - 0.20 * controls["gesture_energy"]
            - 0.16 * controls["directional_stress"]
            - 0.12 * controls["overlap"],
        )
        scale = rng.uniform(min(state.width_mm, state.height_mm) * 0.10, min(state.width_mm, state.height_mm) * 0.30)
        scale *= 1.0 + 0.22 * controls["scale"] + 0.10 * controls["directional_stress"] - 0.08 * min(1.0, form_discipline)
        aspect = rng.uniform(0.78, 1.34)
        rot = rng.uniform(0.0, math.tau)
        c = math.cos(rot)
        s = math.sin(rot)

        points: list[Point] = []
        stride = max(
            1,
            min(
                4,
                int(
                    round(
                        rng.randint(1, 3)
                        * (
                            1.0
                            - 0.14 * controls["continuity"]
                            + 0.08 * controls["gesture_energy"]
                            + 0.05 * min(1.0, form_discipline)
                        )
                    )
                ),
            ),
        )
        for i in range(0, len(raw), stride):
            nx = ((raw[i][0] - min_x) / span_x) * 2.0 - 1.0
            ny = ((raw[i][1] - min_y) / span_y) * 2.0 - 1.0

            lx = nx * scale * aspect
            ly = ny * scale / aspect

            x = seed[0] + lx * c - ly * s
            y = seed[1] + lx * s + ly * c
            points.append(state.clamp_point((x, y)))

        if len(points) < 8:
            return None

        filtered: list[Point] = [points[0]]
        for p in points[1:]:
            q = filtered[-1]
            if math.hypot(p[0] - q[0], p[1] - q[1]) >= 0.6:
                filtered.append(p)

        if len(filtered) < 6:
            return None

        return Stroke(
            points=filtered,
            width_mm=self._stroke_width(rng, 0.56 + 0.06 * controls["gesture_energy"], 1.22 + 0.10 * controls["scale"]),
            intensity=self._stroke_intensity(rng, 0.62, 1.20 + 0.12 * controls["gesture_energy"]),
            agent_name=self.name,
            faction=self.faction,
        )

    def _trace_attractor(self, rng: RandomLike, n_points: int) -> list[Point]:
        a, b, c, d = self._PRESETS[rng.randint(0, len(self._PRESETS) - 1)]
        a += rng.gauss(0.0, 0.05)
        b += rng.gauss(0.0, 0.05)
        c += rng.gauss(0.0, 0.05)
        d += rng.gauss(0.0, 0.05)

        x = rng.uniform(-1.0, 1.0)
        y = rng.uniform(-1.0, 1.0)
        out: list[Point] = []

        burn_in = 42
        total = burn_in + max(64, n_points)
        for i in range(total):
            nx = math.sin(a * y) + c * math.cos(a * x)
            ny = math.sin(b * x) + d * math.cos(b * y)
            x, y = nx, ny
            if i >= burn_in and math.isfinite(x) and math.isfinite(y):
                out.append((x, y))

        return out
