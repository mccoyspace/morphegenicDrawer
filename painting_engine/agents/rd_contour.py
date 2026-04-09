from __future__ import annotations

import math

import numpy as np

from ..config import EngineConfig, Faction
from ..geometry import normalize
from ..randomness import RandomLike
from ..state import CanvasState
from ..types import Point, Stroke
from .base import BaseAgent


def _laplace(field: np.ndarray) -> np.ndarray:
    return (
        -1.0 * field
        + 0.20 * (np.roll(field, 1, axis=0) + np.roll(field, -1, axis=0))
        + 0.20 * (np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1))
        + 0.05 * (
            np.roll(np.roll(field, 1, axis=0), 1, axis=1)
            + np.roll(np.roll(field, 1, axis=0), -1, axis=1)
            + np.roll(np.roll(field, -1, axis=0), 1, axis=1)
            + np.roll(np.roll(field, -1, axis=0), -1, axis=1)
        )
    )


class RDContourAgent(BaseAgent):
    """Gray-Scott-like scalar field with contour-following stroke extraction."""

    def __init__(self, name: str, faction: Faction, config: EngineConfig) -> None:
        super().__init__(name=name, faction=faction, config=config)
        self._canvas_key: tuple[int, int] | None = None
        self._a: np.ndarray | None = None
        self._b: np.ndarray | None = None
        self._tick = 0

    def phase_weight(self, phase: str, turn: int, total_turns: int) -> float:
        weights = {
            "seed": 0.45,
            "grow": 0.92,
            "disrupt": 1.00,
            "resolve": 0.64,
        }
        return weights.get(phase, 0.85)

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        self._ensure_initialized(state, rng)
        self._evolve(rng, steps=max(2, count))

        proposals: list[Stroke] = []
        for _ in range(max(1, count)):
            stroke = self._trace_contour(state, rng)
            if stroke is not None:
                proposals.append(stroke)
        return proposals

    def _ensure_initialized(self, state: CanvasState, rng: RandomLike) -> None:
        key = (int(state.width_mm), int(state.height_mm))
        if self._canvas_key == key and self._a is not None and self._b is not None:
            return

        self._canvas_key = key
        self._tick = 0

        grid_w = max(84, min(360, int(state.width_mm / 13.0)))
        grid_h = max(84, min(360, int(state.height_mm / 13.0)))
        self._a = np.ones((grid_h, grid_w), dtype=np.float32)
        self._b = np.zeros((grid_h, grid_w), dtype=np.float32)

        n_seeds = max(22, int(0.010 * grid_w * grid_h))
        for _ in range(n_seeds):
            cx = rng.randint(2, grid_w - 3)
            cy = rng.randint(2, grid_h - 3)
            radius = rng.randint(1, 3)
            x0 = max(0, cx - radius)
            x1 = min(grid_w - 1, cx + radius)
            y0 = max(0, cy - radius)
            y1 = min(grid_h - 1, cy + radius)
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    if (x - cx) * (x - cx) + (y - cy) * (y - cy) <= radius * radius:
                        self._b[y, x] = 1.0
                        self._a[y, x] = 0.0

    def _evolve(self, rng: RandomLike, steps: int) -> None:
        if self._a is None or self._b is None:
            return

        a = self._a
        b = self._b
        da = 0.95
        db = 0.46

        for _ in range(steps):
            feed = 0.021 + 0.006 * math.sin(self._tick * 0.019)
            kill = 0.052 + 0.008 * math.cos(self._tick * 0.017)
            feed += rng.gauss(0.0, 0.0009)
            kill += rng.gauss(0.0, 0.0009)
            feed = max(0.012, min(0.040, feed))
            kill = max(0.038, min(0.072, kill))

            lap_a = _laplace(a)
            lap_b = _laplace(b)
            reaction = a * b * b

            a = np.clip(a + (da * lap_a - reaction + feed * (1.0 - a)), 0.0, 1.0).astype(np.float32)
            b = np.clip(b + (db * lap_b + reaction - (kill + feed) * b), 0.0, 1.0).astype(np.float32)
            self._tick += 1

        self._a = a
        self._b = b

    def _trace_contour(self, state: CanvasState, rng: RandomLike) -> Stroke | None:
        if self._b is None:
            return None

        iso = rng.uniform(0.20, 0.78)
        mask = np.abs(self._b - iso) < 0.028
        indices = np.argwhere(mask)
        if len(indices) == 0:
            return None

        row, col = indices[rng.randint(0, len(indices) - 1)]
        start = self._grid_to_mm(state, float(col), float(row))
        controls = self._control_profile(state, start)
        shape_emphasis = max(
            0.0,
            min(
                1.0,
                0.40 * controls["continuity"]
                + 0.30 * controls["openness"]
                + 0.18 * controls["anchoring"]
                - 0.24 * controls["overlap"]
                - 0.10 * controls["gesture_energy"],
            ),
        )
        points: list[Point] = [start]
        orient = normalize(state.sample_orientation(start))
        if orient != (0.0, 0.0) and shape_emphasis > 0.34 and controls["continuity"] > 0.12:
            sign = -1.0 if rng.random() < 0.5 else 1.0
            heading = normalize(
                (
                    sign * orient[0] + rng.gauss(0.0, 0.10 * (1.0 - 0.45 * shape_emphasis)),
                    sign * orient[1] + rng.gauss(0.0, 0.10 * (1.0 - 0.45 * shape_emphasis)),
                )
            )
        else:
            heading_angle = rng.uniform(0.0, math.tau)
            heading = (math.cos(heading_angle), math.sin(heading_angle))
        n_steps = max(
            28,
            int(
                round(
                    rng.randint(34, 128)
                    * (1.0 + 0.20 * controls["continuity"] + 0.12 * controls["scale"] + 0.12 * shape_emphasis)
                )
            ),
        )
        step_mm = rng.uniform(8.0, 18.0) * (
            1.0 + 0.12 * controls["scale"] + 0.08 * controls["directional_stress"] + 0.08 * shape_emphasis - 0.03 * controls["continuity"]
        )

        for _ in range(n_steps):
            p = points[-1]
            local = self._control_profile(state, p)
            gx, gy = self._sample_gradient(state, p)
            grad = normalize((gx, gy))
            tangent = normalize((-grad[1], grad[0])) if grad != (0.0, 0.0) else heading
            if tangent == (0.0, 0.0):
                tangent = heading

            if tangent[0] * heading[0] + tangent[1] * heading[1] < 0.0:
                tangent = (-tangent[0], -tangent[1])

            value = self._sample_value(state, p)
            iso_delta = iso - value
            correction = normalize((grad[0] * iso_delta, grad[1] * iso_delta))
            local_shape = max(
                0.0,
                min(
                    1.0,
                    0.40 * local["continuity"]
                    + 0.28 * local["openness"]
                    + 0.18 * local["anchoring"]
                    - 0.22 * local["overlap"],
                ),
            )
            heading_keep = max(
                0.66,
                min(0.94, 0.78 + 0.12 * local["continuity"] + 0.08 * local_shape - 0.06 * local["directional_stress"]),
            )
            tangent_mix = max(0.10, min(0.26, 0.18 + 0.04 * local["directional_stress"] - 0.04 * local_shape))
            correction_mix = max(0.02, min(0.10, 1.0 - heading_keep - tangent_mix))

            heading = normalize(
                (
                    heading_keep * heading[0] + tangent_mix * tangent[0] + correction_mix * correction[0],
                    heading_keep * heading[1] + tangent_mix * tangent[1] + correction_mix * correction[1],
                )
            )
            if heading == (0.0, 0.0):
                heading = tangent

            nxt = self._bounded_step(p, heading, step_mm)
            if math.hypot(nxt[0] - p[0], nxt[1] - p[1]) < 0.2:
                break
            points.append(nxt)

        if len(points) < 4:
            return None

        return Stroke(
            points=points,
            width_mm=self._stroke_width(rng, 0.58 + 0.04 * controls["overlap"], 1.32 + 0.08 * controls["scale"]),
            intensity=self._stroke_intensity(rng, 0.56, 1.08 + 0.08 * controls["continuity"]),
            agent_name=self.name,
            faction=self.faction,
        )

    def _sample_value(self, state: CanvasState, point_mm: Point) -> float:
        if self._b is None:
            return 0.0
        gx, gy = self._to_grid_coords(state, point_mm)
        return self._bilinear(self._b, gx, gy)

    def _sample_gradient(self, state: CanvasState, point_mm: Point) -> Point:
        if self._b is None:
            return (0.0, 0.0)

        gx, gy = self._to_grid_coords(state, point_mm)
        step = 1.0
        x0 = self._bilinear(self._b, gx - step, gy)
        x1 = self._bilinear(self._b, gx + step, gy)
        y0 = self._bilinear(self._b, gx, gy - step)
        y1 = self._bilinear(self._b, gx, gy + step)
        return (x1 - x0, y1 - y0)

    def _to_grid_coords(self, state: CanvasState, point_mm: Point) -> Point:
        if self._b is None:
            return (0.0, 0.0)
        h, w = self._b.shape
        x = (point_mm[0] / max(1.0, state.width_mm)) * (w - 1)
        y = (point_mm[1] / max(1.0, state.height_mm)) * (h - 1)
        return (x, y)

    def _grid_to_mm(self, state: CanvasState, gx: float, gy: float) -> Point:
        if self._b is None:
            return (0.0, 0.0)
        h, w = self._b.shape
        x = (gx / max(1.0, w - 1)) * state.width_mm
        y = (gy / max(1.0, h - 1)) * state.height_mm
        return state.clamp_point((x, y))

    def _bilinear(self, field: np.ndarray, x: float, y: float) -> float:
        h, w = field.shape
        x = max(0.0, min(w - 1.0, x))
        y = max(0.0, min(h - 1.0, y))

        x0 = int(math.floor(x))
        y0 = int(math.floor(y))
        x1 = min(w - 1, x0 + 1)
        y1 = min(h - 1, y0 + 1)

        tx = x - x0
        ty = y - y0

        v00 = float(field[y0, x0])
        v10 = float(field[y0, x1])
        v01 = float(field[y1, x0])
        v11 = float(field[y1, x1])

        top = v00 * (1.0 - tx) + v10 * tx
        bottom = v01 * (1.0 - tx) + v11 * tx
        return top * (1.0 - ty) + bottom * ty
