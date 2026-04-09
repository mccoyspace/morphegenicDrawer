from __future__ import annotations

import math

import numpy as np

from ..config import EngineConfig, Faction
from ..geometry import normalize
from ..randomness import RandomLike
from ..state import CanvasState
from ..types import Point, Stroke
from .base import BaseAgent


def _blur(field: np.ndarray) -> np.ndarray:
    return (
        field
        + np.roll(field, 1, axis=0)
        + np.roll(field, -1, axis=0)
        + np.roll(field, 1, axis=1)
        + np.roll(field, -1, axis=1)
        + np.roll(np.roll(field, 1, axis=0), 1, axis=1)
        + np.roll(np.roll(field, 1, axis=0), -1, axis=1)
        + np.roll(np.roll(field, -1, axis=0), 1, axis=1)
        + np.roll(np.roll(field, -1, axis=0), -1, axis=1)
    ) / 9.0


class FieldContourAgent(BaseAgent):
    """Trace contours through a composite scalar field built from canvas state and territory roles."""

    def __init__(self, name: str, faction: Faction, config: EngineConfig) -> None:
        super().__init__(name=name, faction=faction, config=config)
        self._canvas_key: tuple[int, int] | None = None
        self._field: np.ndarray | None = None
        self._grad_x: np.ndarray | None = None
        self._grad_y: np.ndarray | None = None
        self._tick = 0

    def phase_weight(self, phase: str, turn: int, total_turns: int) -> float:
        weights = {
            "seed": 0.66,
            "grow": 1.04,
            "disrupt": 0.54,
            "resolve": 0.96,
        }
        return weights.get(phase, 0.8)

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        self._ensure_field(state)
        proposals: list[Stroke] = []
        for _ in range(max(1, count)):
            stroke = self._trace_contour(state, rng)
            if stroke is not None:
                proposals.append(stroke)
        self._tick += 1
        return proposals

    def _ensure_field(self, state: CanvasState) -> None:
        key = (int(state.width_mm), int(state.height_mm))
        if self._canvas_key != key:
            self._canvas_key = key
        self._rebuild_field(state)

    def _rebuild_field(self, state: CanvasState) -> None:
        grid_w = max(104, min(320, int(state.width_mm / 11.0)))
        grid_h = max(104, min(320, int(state.height_mm / 11.0)))

        px_x = np.linspace(0, state.width_px - 1, grid_w).astype(np.int32)
        px_y = np.linspace(0, state.height_px - 1, grid_h).astype(np.int32)
        board_x = np.linspace(0, state.order_influence.shape[1] - 1, grid_w).astype(np.int32)
        board_y = np.linspace(0, state.order_influence.shape[0] - 1, grid_h).astype(np.int32)

        coverage = state.coverage[np.ix_(px_y, px_x)].astype(np.float32)
        tension = state.tension[np.ix_(px_y, px_x)].astype(np.float32)
        order = state.order_influence[np.ix_(board_y, board_x)].astype(np.float32)
        chaos = state.chaos_influence[np.ix_(board_y, board_x)].astype(np.float32)
        guidance_density = state.guidance_density[np.ix_(board_y, board_x)].astype(np.float32)
        guidance_order = state.guidance_order[np.ix_(board_y, board_x)].astype(np.float32)
        guidance_energy = state.guidance_energy[np.ix_(board_y, board_x)].astype(np.float32)
        dominance = np.tanh((order - chaos) / 5.0).astype(np.float32)

        role_map = np.zeros((grid_h, grid_w), dtype=np.float32)
        boundary_map = np.zeros((grid_h, grid_w), dtype=np.float32)
        permeability_map = np.full((grid_h, grid_w), 0.5, dtype=np.float32)

        if state.has_territories():
            board_role = np.zeros_like(state.zone_assignments, dtype=np.float32)
            board_perm = np.full_like(state.zone_assignments, 0.5, dtype=np.float32)
            board_boundary = np.zeros_like(state.zone_assignments, dtype=np.float32)

            role_values = {
                "anchor": 0.26,
                "counterweight": 0.14,
                "form": 0.30,
                "field": 0.08,
                "reserve": -0.24,
                "tension": 0.04,
                "conduit": 0.18,
            }

            for idx, territory in enumerate(state.territories):
                mask = state.zone_assignments == idx
                board_role[mask] = role_values.get(territory.role, 0.0)
                board_perm[mask] = float(territory.permeability)

            board_idx = state.zone_assignments
            same_up = np.roll(board_idx, 1, axis=0) == board_idx
            same_down = np.roll(board_idx, -1, axis=0) == board_idx
            same_left = np.roll(board_idx, 1, axis=1) == board_idx
            same_right = np.roll(board_idx, -1, axis=1) == board_idx
            board_boundary = (~(same_up & same_down & same_left & same_right)).astype(np.float32)
            if board_boundary.shape[0] > 2:
                board_boundary[0, :] = board_boundary[1, :]
                board_boundary[-1, :] = board_boundary[-2, :]
            if board_boundary.shape[1] > 2:
                board_boundary[:, 0] = board_boundary[:, 1]
                board_boundary[:, -1] = board_boundary[:, -2]

            role_map = board_role[np.ix_(board_y, board_x)]
            boundary_map = board_boundary[np.ix_(board_y, board_x)]
            permeability_map = board_perm[np.ix_(board_y, board_x)]

        x_axis = np.linspace(0.0, 1.0, grid_w, dtype=np.float32)
        y_axis = np.linspace(0.0, 1.0, grid_h, dtype=np.float32)
        xx, yy = np.meshgrid(x_axis, y_axis)
        wave = np.sin((2.2 + 0.08 * self._tick) * math.tau * xx + 0.6 * self._tick) * np.cos(
            (1.7 + 0.05 * self._tick) * math.tau * yy - 0.4 * self._tick
        )

        field = (
            0.30 * (1.0 - coverage)
            + 0.24 * tension
            + 0.14 * (1.0 - np.abs(dominance))
            + 0.08 * guidance_density
            + 0.16 * guidance_order
            - 0.06 * guidance_energy
            + 0.14 * boundary_map * (1.0 + 0.35 * (0.5 - permeability_map))
            + 0.18 * role_map
            + 0.04 * wave.astype(np.float32)
        ).astype(np.float32)

        field = _blur(_blur(field))
        field -= float(field.min())
        max_value = float(field.max())
        if max_value > 1e-6:
            field /= max_value

        grad_y, grad_x = np.gradient(field)
        self._field = field.astype(np.float32)
        self._grad_x = grad_x.astype(np.float32)
        self._grad_y = grad_y.astype(np.float32)

    def _trace_contour(self, state: CanvasState, rng: RandomLike) -> Stroke | None:
        if self._field is None:
            return None

        start = state.choose_seed_point(rng, faction="neutral", agent_name=self.name)
        controls = self._control_profile(state, start)
        zone_role = state.sample_zone_role(start)
        zone_boundary = state.sample_zone_boundary_proximity(start)
        shape_emphasis = max(
            0.0,
            min(
                1.0,
                0.42 * controls["continuity"]
                + 0.30 * controls["openness"]
                + 0.20 * controls["anchoring"]
                - 0.22 * controls["overlap"]
                - 0.12 * controls["gesture_energy"],
            ),
        )

        base_value = self._sample_value(state, start)
        iso_shift = rng.uniform(-0.08, 0.08) * (1.0 - 0.45 * shape_emphasis)
        if zone_role in {"form", "anchor"}:
            iso_shift *= 0.55
        elif zone_role == "reserve":
            iso_shift += 0.06
        iso = max(0.08, min(0.92, base_value + iso_shift))

        grad = normalize(self._sample_gradient(state, start))
        orient = normalize(state.sample_orientation(start))
        if grad != (0.0, 0.0):
            heading = normalize((-grad[1], grad[0]))
        elif orient != (0.0, 0.0):
            heading = orient
        else:
            ang = rng.uniform(0.0, math.tau)
            heading = (math.cos(ang), math.sin(ang))
        if rng.random() < 0.5:
            heading = (-heading[0], -heading[1])

        points: list[Point] = [start]
        n_steps = max(
            28,
            int(
                round(
                    rng.randint(34, 118)
                    * (
                        1.0
                        + 0.18 * controls["continuity"]
                        + 0.12 * controls["scale"]
                        + 0.10 * shape_emphasis
                        - 0.08 * controls["overlap"]
                    )
                )
            ),
        )
        step_mm = rng.uniform(7.0, 16.0) * (
            1.0
            + 0.12 * controls["scale"]
            + 0.08 * controls["directional_stress"]
            - 0.08 * controls["overlap"]
            - 0.06 * controls["continuity"]
        )
        if zone_role == "reserve":
            step_mm *= 0.92
        elif zone_role in {"form", "anchor"}:
            step_mm *= 0.96

        for _ in range(n_steps):
            point = points[-1]
            local = self._control_profile(state, point)
            local_role = state.sample_zone_role(point)
            local_boundary = state.sample_zone_boundary_proximity(point)
            gx, gy = self._sample_gradient(state, point)
            grad = normalize((gx, gy))
            tangent = normalize((-grad[1], grad[0])) if grad != (0.0, 0.0) else heading
            if tangent == (0.0, 0.0):
                tangent = heading
            if tangent[0] * heading[0] + tangent[1] * heading[1] < 0.0:
                tangent = (-tangent[0], -tangent[1])

            orient = normalize(state.sample_orientation(point))
            value = self._sample_value(state, point)
            iso_delta = iso - value
            correction = normalize((grad[0] * iso_delta, grad[1] * iso_delta))
            if correction == (0.0, 0.0):
                correction = grad

            local_shape = max(
                0.0,
                min(
                    1.0,
                    0.44 * local["continuity"]
                    + 0.24 * local["openness"]
                    + 0.18 * local["anchoring"]
                    - 0.20 * local["overlap"]
                    - 0.10 * local["gesture_energy"],
                ),
            )
            heading_keep = max(
                0.58,
                min(
                    0.92,
                    0.72
                    + 0.10 * local["continuity"]
                    + 0.06 * local["directional_stress"]
                    - 0.06 * local_shape,
                ),
            )
            tangent_mix = max(
                0.12,
                min(
                    0.30,
                    0.18
                    + 0.06 * local_shape
                    + 0.04 * local_boundary
                    - 0.04 * local["directional_stress"],
                ),
            )
            correction_mix = max(0.03, min(0.18, 1.0 - heading_keep - tangent_mix))

            if local_role in {"form", "anchor"}:
                correction_mix = min(0.24, correction_mix + 0.04 + 0.03 * local_boundary)
                tangent_mix = min(0.34, tangent_mix + 0.03)
                heading_keep = max(0.52, heading_keep - 0.04)
            elif local_role == "reserve":
                heading_keep = min(0.94, heading_keep + 0.06)
                correction_mix = max(0.02, correction_mix - 0.03)
            elif local_role in {"conduit", "field"}:
                tangent_mix = min(0.34, tangent_mix + 0.02)

            if orient != (0.0, 0.0):
                orient_mix = max(0.0, min(0.14, 0.04 + 0.08 * local["directional_stress"]))
            else:
                orient_mix = 0.0
            if len(points) > 10 and local_role in {"form", "anchor"}:
                to_start = normalize((start[0] - point[0], start[1] - point[1]))
                closure_mix = max(0.0, min(0.12, 0.04 + 0.05 * local_shape + 0.04 * local_boundary))
            else:
                to_start = (0.0, 0.0)
                closure_mix = 0.0

            heading = normalize(
                (
                    heading_keep * heading[0]
                    + tangent_mix * tangent[0]
                    + correction_mix * correction[0]
                    + orient_mix * orient[0]
                    + closure_mix * to_start[0],
                    heading_keep * heading[1]
                    + tangent_mix * tangent[1]
                    + correction_mix * correction[1]
                    + orient_mix * orient[1]
                    + closure_mix * to_start[1],
                )
            )
            if heading == (0.0, 0.0):
                heading = tangent

            nxt = self._bounded_step(point, heading, step_mm)
            if math.hypot(nxt[0] - point[0], nxt[1] - point[1]) < 0.25:
                break
            points.append(nxt)

            if (
                len(points) > 14
                and local_role in {"form", "anchor"}
                and math.hypot(nxt[0] - start[0], nxt[1] - start[1]) < step_mm * 1.2
            ):
                points.append(start)
                break

        filtered: list[Point] = [points[0]]
        for point in points[1:]:
            prev = filtered[-1]
            if math.hypot(point[0] - prev[0], point[1] - prev[1]) >= 0.8:
                filtered.append(point)
        if len(filtered) < 4:
            return None

        return Stroke(
            points=filtered,
            width_mm=self._stroke_width(
                rng,
                0.52 + 0.04 * controls["continuity"] - 0.04 * controls["overlap"],
                1.18 + 0.10 * controls["scale"] + 0.06 * shape_emphasis,
            ),
            intensity=self._stroke_intensity(
                rng,
                0.54,
                1.04 + 0.10 * controls["continuity"] + 0.06 * controls["openness"],
            ),
            agent_name=self.name,
            faction=self.faction,
        )

    def _sample_value(self, state: CanvasState, point_mm: Point) -> float:
        if self._field is None:
            return 0.0
        gx, gy = self._to_grid_coords(state, point_mm)
        return self._bilinear(self._field, gx, gy)

    def _sample_gradient(self, state: CanvasState, point_mm: Point) -> Point:
        if self._grad_x is None or self._grad_y is None:
            return (0.0, 0.0)
        gx, gy = self._to_grid_coords(state, point_mm)
        return (self._bilinear(self._grad_x, gx, gy), self._bilinear(self._grad_y, gx, gy))

    def _to_grid_coords(self, state: CanvasState, point_mm: Point) -> Point:
        if self._field is None:
            return (0.0, 0.0)
        h, w = self._field.shape
        x = (point_mm[0] / max(1.0, state.width_mm)) * (w - 1)
        y = (point_mm[1] / max(1.0, state.height_mm)) * (h - 1)
        return (x, y)

    def _bilinear(self, field: np.ndarray, x: float, y: float) -> float:
        h, w = field.shape
        x = max(0.0, min(w - 1.0, x))
        y = max(0.0, min(h - 1.0, y))

        x0 = int(math.floor(x))
        x1 = min(w - 1, x0 + 1)
        y0 = int(math.floor(y))
        y1 = min(h - 1, y0 + 1)
        tx = x - x0
        ty = y - y0

        a = float(field[y0, x0]) * (1.0 - tx) + float(field[y0, x1]) * tx
        b = float(field[y1, x0]) * (1.0 - tx) + float(field[y1, x1]) * tx
        return a * (1.0 - ty) + b * ty
