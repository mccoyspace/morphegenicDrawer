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


class TransitionFieldAgent(BaseAgent):
    """Excitable transition fronts inspired by CA/BZ region-state dynamics."""

    def __init__(self, name: str, faction: Faction, config: EngineConfig) -> None:
        super().__init__(name=name, faction=faction, config=config)
        self._canvas_key: tuple[int, int] | None = None
        self._grid_w = 0
        self._grid_h = 0
        self._activator: np.ndarray | None = None
        self._recovery: np.ndarray | None = None
        self._role_map: np.ndarray | None = None
        self._perm_map: np.ndarray | None = None
        self._boundary_map: np.ndarray | None = None
        self._grad_x: np.ndarray | None = None
        self._grad_y: np.ndarray | None = None
        self._tick = 0

    def phase_weight(self, phase: str, turn: int, total_turns: int) -> float:
        weights = {
            "seed": 0.76,
            "grow": 1.02,
            "disrupt": 1.00,
            "resolve": 0.90,
        }
        return weights.get(phase, 0.86)

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        self._ensure_initialized(state, rng)
        proposals: list[Stroke] = []
        evolve_steps = max(1, min(4, int(round(1 + 0.5 * max(1, count)))))
        for _ in range(evolve_steps):
            self._evolve(state, rng)
        for _ in range(max(1, count)):
            stroke = self._emit_front(state, rng)
            if stroke is not None:
                proposals.append(stroke)
            if rng.random() < 0.28:
                self._evolve(state, rng)
        self._tick += 1
        return proposals

    def _ensure_initialized(self, state: CanvasState, rng: RandomLike) -> None:
        key = (int(state.width_mm), int(state.height_mm))
        if self._canvas_key == key and self._activator is not None and self._recovery is not None:
            return

        self._canvas_key = key
        self._grid_w = max(112, min(320, int(state.width_mm / 10.5)))
        self._grid_h = max(112, min(320, int(state.height_mm / 10.5)))
        self._activator = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)
        self._recovery = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)
        self._role_map = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)
        self._perm_map = np.full((self._grid_h, self._grid_w), 0.5, dtype=np.float32)
        self._boundary_map = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)
        self._grad_x = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)
        self._grad_y = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)
        self._seed_initial_fronts(state, rng)
        self._refresh_role_maps(state)
        self._refresh_gradients()

    def _seed_initial_fronts(self, state: CanvasState, rng: RandomLike) -> None:
        if self._activator is None or self._recovery is None:
            return
        seed_count = max(5, min(14, int((state.width_mm * state.height_mm) / (900.0 * 900.0)) + 3))
        for _ in range(seed_count):
            point = state.choose_seed_point(rng, faction="neutral", agent_name=self.name)
            gx, gy = self._mm_to_grid(state, point)
            radius = rng.randint(2, 5)
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if dx * dx + dy * dy > radius * radius:
                        continue
                    ix = max(0, min(self._grid_w - 1, gx + dx))
                    iy = max(0, min(self._grid_h - 1, gy + dy))
                    falloff = 1.0 - (dx * dx + dy * dy) / max(1.0, float(radius * radius + 1))
                    self._activator[iy, ix] = max(self._activator[iy, ix], 0.8 * falloff + rng.uniform(0.08, 0.24))
                    self._recovery[iy, ix] += 0.04 * falloff

    def _refresh_role_maps(self, state: CanvasState) -> None:
        if self._role_map is None or self._perm_map is None or self._boundary_map is None:
            return

        board_x = np.linspace(0, state.order_influence.shape[1] - 1, self._grid_w).astype(np.int32)
        board_y = np.linspace(0, state.order_influence.shape[0] - 1, self._grid_h).astype(np.int32)
        role_map = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)
        perm_map = np.full((self._grid_h, self._grid_w), 0.5, dtype=np.float32)
        boundary_map = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)

        if state.has_territories():
            board_role = np.zeros_like(state.zone_assignments, dtype=np.float32)
            board_perm = np.full_like(state.zone_assignments, 0.5, dtype=np.float32)
            board_boundary = np.zeros_like(state.zone_assignments, dtype=np.float32)
            role_values = {
                "anchor": 0.12,
                "counterweight": 0.06,
                "form": 0.20,
                "field": 0.14,
                "reserve": -0.26,
                "tension": 0.20,
                "conduit": 0.16,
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
            perm_map = board_perm[np.ix_(board_y, board_x)]
            boundary_map = board_boundary[np.ix_(board_y, board_x)]

        self._role_map = role_map
        self._perm_map = perm_map
        self._boundary_map = boundary_map

    def _evolve(self, state: CanvasState, rng: RandomLike) -> None:
        if self._activator is None or self._recovery is None:
            return
        self._refresh_role_maps(state)
        board_x = np.linspace(0, state.order_influence.shape[1] - 1, self._grid_w).astype(np.int32)
        board_y = np.linspace(0, state.order_influence.shape[0] - 1, self._grid_h).astype(np.int32)
        guidance_density = state.guidance_density[np.ix_(board_y, board_x)].astype(np.float32)
        guidance_order = state.guidance_order[np.ix_(board_y, board_x)].astype(np.float32)
        guidance_energy = state.guidance_energy[np.ix_(board_y, board_x)].astype(np.float32)
        order = state.order_influence[np.ix_(board_y, board_x)].astype(np.float32)
        chaos = state.chaos_influence[np.ix_(board_y, board_x)].astype(np.float32)
        dominance = np.tanh((order - chaos) / 5.0).astype(np.float32)

        a = self._activator
        r = self._recovery
        role = self._role_map if self._role_map is not None else 0.0
        perm = self._perm_map if self._perm_map is not None else 0.5
        boundary = self._boundary_map if self._boundary_map is not None else 0.0

        lap_a = _blur(a) - a
        lap_r = _blur(r) - r
        excitability = (
            0.26 * role
            + 0.18 * guidance_energy
            - 0.10 * guidance_order
            - 0.08 * guidance_density
            + 0.06 * boundary * (perm - 0.4)
            + 0.06 * np.maximum(0.0, -dominance)
        ).astype(np.float32)
        diff_a = 0.18 + 0.10 * perm + 0.04 * boundary
        diff_r = 0.06 + 0.02 * (1.0 - perm)

        da = a - a * a * a - r + diff_a * lap_a + excitability
        dr = 0.32 * (a - 0.55 * r + 0.25 * guidance_order - 0.08 * guidance_energy) + diff_r * lap_r
        a += 0.18 * da
        r += 0.12 * dr

        reserve_mask = role < -0.08
        if np.any(reserve_mask):
            a[reserve_mask] *= 0.94
            r[reserve_mask] *= 0.98

        np.clip(a, -1.6, 1.6, out=a)
        np.clip(r, -1.6, 1.6, out=r)

        if rng.random() < 0.26 or float(np.mean(np.abs(a))) < 0.08:
            point = state.choose_seed_point(rng, faction="neutral", agent_name=self.name)
            gx, gy = self._mm_to_grid(state, point)
            radius = rng.randint(2, 4)
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if dx * dx + dy * dy > radius * radius:
                        continue
                    ix = max(0, min(self._grid_w - 1, gx + dx))
                    iy = max(0, min(self._grid_h - 1, gy + dy))
                    bump = 0.44 + 0.18 * rng.random()
                    a[iy, ix] += bump
                    r[iy, ix] += 0.06 * bump

        self._refresh_gradients()

    def _refresh_gradients(self) -> None:
        if self._activator is None or self._grad_x is None or self._grad_y is None:
            return
        smooth = _blur(self._activator)
        grad_y, grad_x = np.gradient(smooth)
        self._grad_x = grad_x.astype(np.float32)
        self._grad_y = grad_y.astype(np.float32)

    def _emit_front(self, state: CanvasState, rng: RandomLike) -> Stroke | None:
        if self._activator is None or self._grad_x is None or self._grad_y is None:
            return None
        start = self._choose_front_start(state, rng)
        if start is None:
            return None
        controls = self._control_profile(state, start)
        zone_role = state.sample_zone_role(start)
        boundary = state.sample_zone_boundary_proximity(start)

        iso = rng.uniform(-0.10, 0.14)
        if zone_role in {"form", "anchor"}:
            iso *= 0.55
        elif zone_role in {"tension", "conduit"}:
            iso += 0.04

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
            24,
            min(
                104,
                int(
                    round(
                        rng.randint(28, 86)
                        * (
                            1.0
                            + 0.20 * controls["directional_stress"]
                            + 0.16 * controls["gesture_energy"]
                            + 0.12 * controls["continuity"]
                            + 0.08 * boundary
                        )
                    )
                ),
            ),
        )
        step_mm = rng.uniform(6.0, 13.0) * (
            1.0
            + 0.10 * controls["scale"]
            + 0.10 * controls["directional_stress"]
            + 0.08 * controls["gesture_energy"]
            - 0.08 * controls["overlap"]
        )
        if zone_role == "reserve":
            step_mm *= 0.90
        elif zone_role in {"tension", "conduit"}:
            step_mm *= 1.05

        for _ in range(n_steps):
            point = points[-1]
            local = self._control_profile(state, point)
            local_role = state.sample_zone_role(point)
            grad = normalize(self._sample_gradient(state, point))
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
            transition_energy = max(
                0.0,
                min(
                    1.0,
                    0.40 * local["directional_stress"]
                    + 0.30 * local["gesture_energy"]
                    + 0.12 * local["branching"]
                    - 0.22 * max(0.0, local["continuity"])
                    - 0.10 * max(0.0, local["anchoring"]),
                ),
            )
            form_discipline = max(0.0, min(1.0, 0.42 * local["continuity"] + 0.28 * local["anchoring"] + 0.18 * local["openness"] - 0.18 * local["overlap"] - 0.10 * local["gesture_energy"]))
            noise = normalize((rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)))
            if noise == (0.0, 0.0):
                noise = tangent
            blend = (
                tangent[0] * (0.48 + 0.16 * transition_energy + 0.16 * form_discipline)
                + correction[0] * (0.18 + 0.18 * form_discipline)
                + orient[0] * (0.08 + 0.10 * max(0.0, local["continuity"]))
                + noise[0] * max(0.02, 0.05 + 0.12 * transition_energy - 0.04 * form_discipline)
            )
            blend_y = (
                tangent[1] * (0.48 + 0.16 * transition_energy + 0.16 * form_discipline)
                + correction[1] * (0.18 + 0.18 * form_discipline)
                + orient[1] * (0.08 + 0.10 * max(0.0, local["continuity"]))
                + noise[1] * max(0.02, 0.05 + 0.12 * transition_energy - 0.04 * form_discipline)
            )
            heading = normalize((blend, blend_y))
            if heading == (0.0, 0.0):
                break

            if local_role == "reserve":
                step = step_mm * 0.88
            elif local_role in {"form", "anchor"}:
                step = step_mm * (0.92 + 0.04 * form_discipline)
            elif local_role in {"tension", "conduit"}:
                step = step_mm * (1.02 + 0.10 * transition_energy)
            else:
                step = step_mm
            next_point = self._bounded_step(point, heading, step)
            if math.hypot(next_point[0] - point[0], next_point[1] - point[1]) < 0.5:
                break
            if not points or math.hypot(next_point[0] - points[-1][0], next_point[1] - points[-1][1]) >= self.config.brush_width_mm * 0.36:
                points.append(next_point)

        if len(points) < 4:
            return None

        return Stroke(
            points=points,
            width_mm=self._stroke_width(
                rng,
                0.44 + 0.06 * controls["directional_stress"] + 0.06 * controls["continuity"],
                1.04 + 0.12 * controls["scale"] + 0.10 * controls["gesture_energy"],
            ),
            intensity=self._stroke_intensity(
                rng,
                0.54,
                1.06 + 0.12 * controls["gesture_energy"] + 0.10 * controls["directional_stress"],
            ),
            agent_name=self.name,
            faction=self.faction,
        )

    def _choose_front_start(self, state: CanvasState, rng: RandomLike) -> Point | None:
        if self._activator is None or self._grad_x is None or self._grad_y is None:
            return None
        best: tuple[int, int] | None = None
        best_score = -1e9
        sample_count = 72
        for _ in range(sample_count):
            gx = rng.randint(0, self._grid_w - 1)
            gy = rng.randint(0, self._grid_h - 1)
            value = float(self._activator[gy, gx])
            grad_mag = math.hypot(float(self._grad_x[gy, gx]), float(self._grad_y[gy, gx]))
            point = self._grid_to_mm(state, gx, gy)
            controls = self._control_profile(state, point)
            zone_bias = state.sample_zone_module_bias(point, self.name)
            zone_role = state.sample_zone_role(point)
            tension = state.sample_tension(point)
            form_bias = max(
                0.0,
                0.38 * controls["continuity"]
                + 0.30 * controls["anchoring"]
                + 0.22 * controls["openness"]
                - 0.12 * controls["gesture_energy"]
                - 0.08 * controls["overlap"],
            )
            energy_bias = max(
                0.0,
                0.42 * controls["directional_stress"]
                + 0.26 * controls["gesture_energy"]
                + 0.12 * controls["branching"],
            )
            score = (
                0.40 * (1.0 - min(1.0, abs(value) / 0.7))
                + 0.28 * min(1.0, grad_mag * 2.0)
                + 0.14 * tension
                + 0.12 * (zone_bias - 1.0)
                + 0.06 * energy_bias
                + 0.06 * form_bias
            )
            if zone_role in {"form", "anchor"}:
                score += 0.04 + 0.10 * form_bias
            elif zone_role in {"tension", "conduit"}:
                score += 0.04 + 0.08 * energy_bias
            elif zone_role == "field":
                score += 0.04 + 0.03 * max(form_bias, energy_bias)
            elif zone_role == "reserve":
                score -= 0.08
            if score > best_score:
                best_score = score
                best = (gx, gy)
        if best is None:
            return None
        return self._grid_to_mm(state, best[0], best[1])

    def _sample_value(self, state: CanvasState, point: Point) -> float:
        if self._activator is None:
            return 0.0
        gx, gy = self._mm_to_grid(state, point)
        return float(self._activator[gy, gx])

    def _sample_gradient(self, state: CanvasState, point: Point) -> Point:
        if self._grad_x is None or self._grad_y is None:
            return (0.0, 0.0)
        gx, gy = self._mm_to_grid(state, point)
        return (float(self._grad_x[gy, gx]), float(self._grad_y[gy, gx]))

    def _mm_to_grid(self, state: CanvasState, point: Point) -> tuple[int, int]:
        gx = int((point[0] / max(1.0, state.width_mm)) * max(1, self._grid_w - 1))
        gy = int((point[1] / max(1.0, state.height_mm)) * max(1, self._grid_h - 1))
        return (max(0, min(self._grid_w - 1, gx)), max(0, min(self._grid_h - 1, gy)))

    def _grid_to_mm(self, state: CanvasState, gx: int, gy: int) -> Point:
        x = ((float(gx) + 0.5) / max(1.0, self._grid_w)) * state.width_mm
        y = ((float(gy) + 0.5) / max(1.0, self._grid_h)) * state.height_mm
        return state.clamp_point((x, y))
