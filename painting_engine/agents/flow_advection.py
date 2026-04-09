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


class FlowAdvectionAgent(BaseAgent):
    """Trace streamlines through a territory-aware advection field."""

    def __init__(self, name: str, faction: Faction, config: EngineConfig) -> None:
        super().__init__(name=name, faction=faction, config=config)
        self._canvas_key: tuple[int, int] | None = None
        self._vx: np.ndarray | None = None
        self._vy: np.ndarray | None = None
        self._speed: np.ndarray | None = None
        self._grid_w = 0
        self._grid_h = 0
        self._tick = 0

    def phase_weight(self, phase: str, turn: int, total_turns: int) -> float:
        weights = {
            "seed": 0.56,
            "grow": 1.02,
            "disrupt": 1.14,
            "resolve": 0.68,
        }
        return weights.get(phase, 0.82)

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        self._ensure_field(state)
        proposals: list[Stroke] = []
        for _ in range(max(1, count)):
            stroke = self._trace_streamline(state, rng)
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
        self._grid_w = max(108, min(320, int(state.width_mm / 10.0)))
        self._grid_h = max(108, min(320, int(state.height_mm / 10.0)))

        px_x = np.linspace(0, state.width_px - 1, self._grid_w).astype(np.int32)
        px_y = np.linspace(0, state.height_px - 1, self._grid_h).astype(np.int32)
        board_x = np.linspace(0, state.order_influence.shape[1] - 1, self._grid_w).astype(np.int32)
        board_y = np.linspace(0, state.order_influence.shape[0] - 1, self._grid_h).astype(np.int32)

        coverage = state.coverage[np.ix_(px_y, px_x)].astype(np.float32)
        tension = state.tension[np.ix_(px_y, px_x)].astype(np.float32)
        dir_x = state.dir_x[np.ix_(px_y, px_x)].astype(np.float32)
        dir_y = state.dir_y[np.ix_(px_y, px_x)].astype(np.float32)
        order = state.order_influence[np.ix_(board_y, board_x)].astype(np.float32)
        chaos = state.chaos_influence[np.ix_(board_y, board_x)].astype(np.float32)
        guidance_density = state.guidance_density[np.ix_(board_y, board_x)].astype(np.float32)
        guidance_order = state.guidance_order[np.ix_(board_y, board_x)].astype(np.float32)
        guidance_energy = state.guidance_energy[np.ix_(board_y, board_x)].astype(np.float32)
        dominance = np.tanh((order - chaos) / 5.0).astype(np.float32)

        orient_mag = np.sqrt(dir_x * dir_x + dir_y * dir_y) + 1e-6
        orient_x = dir_x / orient_mag
        orient_y = dir_y / orient_mag

        grad_cov_y, grad_cov_x = np.gradient(_blur(coverage))
        grad_ten_y, grad_ten_x = np.gradient(_blur(tension))
        curl_x = -grad_ten_y
        curl_y = grad_ten_x
        curl_mag = np.sqrt(curl_x * curl_x + curl_y * curl_y) + 1e-6
        curl_x /= curl_mag
        curl_y /= curl_mag

        role_map = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)
        boundary_map = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)
        permeability_map = np.full((self._grid_h, self._grid_w), 0.5, dtype=np.float32)
        zone_vx = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)
        zone_vy = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)

        if state.has_territories():
            board_role = np.zeros_like(state.zone_assignments, dtype=np.float32)
            board_perm = np.full_like(state.zone_assignments, 0.5, dtype=np.float32)
            board_boundary = np.zeros_like(state.zone_assignments, dtype=np.float32)
            board_vx = np.zeros_like(state.order_influence, dtype=np.float32)
            board_vy = np.zeros_like(state.order_influence, dtype=np.float32)
            yy, xx = np.indices(state.zone_assignments.shape, dtype=np.float32)
            canvas_center = np.array(
                [state.order_influence.shape[1] * 0.5, state.order_influence.shape[0] * 0.5],
                dtype=np.float32,
            )

            role_values = {
                "anchor": -0.10,
                "counterweight": 0.06,
                "form": 0.14,
                "field": 0.20,
                "reserve": -0.24,
                "tension": 0.28,
                "conduit": 0.24,
            }

            for idx, territory in enumerate(state.territories):
                mask = state.zone_assignments == idx
                if not np.any(mask):
                    continue
                board_role[mask] = role_values.get(territory.role, 0.0)
                board_perm[mask] = float(territory.permeability)

                center = np.array(
                    [territory.centroid_mm[0] / state.influence_cell_mm, territory.centroid_mm[1] / state.influence_cell_mm],
                    dtype=np.float32,
                )
                dx = xx - center[0]
                dy = yy - center[1]
                dist = np.sqrt(dx * dx + dy * dy) + 1e-6
                radial_x = dx / dist
                radial_y = dy / dist
                tangent_x = -radial_y
                tangent_y = radial_x

                span_horizontal = territory.width_mm >= territory.height_mm
                axis = np.array([1.0, 0.0], dtype=np.float32) if span_horizontal else np.array([0.0, 1.0], dtype=np.float32)
                center_vec = center - canvas_center
                center_norm = np.linalg.norm(center_vec)
                if center_norm > 1e-6:
                    center_dir = center_vec / center_norm
                else:
                    center_dir = axis
                diag = np.array([center_dir[0] + center_dir[1], center_dir[1] - center_dir[0]], dtype=np.float32)
                diag_norm = np.linalg.norm(diag)
                if diag_norm > 1e-6:
                    diag /= diag_norm
                else:
                    diag = axis

                if territory.role == "anchor":
                    pref_x = -0.74 * radial_x + 0.20 * tangent_x + 0.06 * axis[0]
                    pref_y = -0.74 * radial_y + 0.20 * tangent_y + 0.06 * axis[1]
                elif territory.role == "counterweight":
                    pref_x = 0.40 * tangent_x - 0.26 * radial_x + 0.24 * axis[0]
                    pref_y = 0.40 * tangent_y - 0.26 * radial_y + 0.24 * axis[1]
                elif territory.role == "form":
                    pref_x = 0.48 * tangent_x - 0.18 * radial_x + 0.28 * axis[0]
                    pref_y = 0.48 * tangent_y - 0.18 * radial_y + 0.28 * axis[1]
                elif territory.role == "field":
                    pref_x = 0.62 * tangent_x + 0.32 * axis[0]
                    pref_y = 0.62 * tangent_y + 0.32 * axis[1]
                elif territory.role == "reserve":
                    pref_x = 0.54 * radial_x - 0.16 * tangent_x
                    pref_y = 0.54 * radial_y - 0.16 * tangent_y
                elif territory.role == "tension":
                    pref_x = 0.54 * diag[0] + 0.28 * tangent_x + 0.14 * radial_x
                    pref_y = 0.54 * diag[1] + 0.28 * tangent_y + 0.14 * radial_y
                else:  # conduit
                    pref_x = 0.66 * axis[0] + 0.22 * tangent_x - 0.08 * radial_x
                    pref_y = 0.66 * axis[1] + 0.22 * tangent_y - 0.08 * radial_y

                board_vx[mask] = pref_x[mask]
                board_vy[mask] = pref_y[mask]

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
            zone_vx = board_vx[np.ix_(board_y, board_x)]
            zone_vy = board_vy[np.ix_(board_y, board_x)]

        x_axis = np.linspace(0.0, 1.0, self._grid_w, dtype=np.float32)
        y_axis = np.linspace(0.0, 1.0, self._grid_h, dtype=np.float32)
        xx, yy = np.meshgrid(x_axis, y_axis)
        phase = 0.16 * self._tick
        wave_x = np.sin((1.8 + 0.12 * guidance_energy) * math.tau * yy + phase) + np.cos((2.4 + 0.10 * guidance_order) * math.tau * xx - 0.7 * phase)
        wave_y = np.cos((1.5 + 0.10 * guidance_energy) * math.tau * xx - 0.5 * phase) - np.sin((2.1 + 0.08 * guidance_order) * math.tau * yy + 0.6 * phase)
        wave_mag = np.sqrt(wave_x * wave_x + wave_y * wave_y) + 1e-6
        wave_x /= wave_mag
        wave_y /= wave_mag

        repel_x = -grad_cov_x.astype(np.float32)
        repel_y = -grad_cov_y.astype(np.float32)
        repel_mag = np.sqrt(repel_x * repel_x + repel_y * repel_y) + 1e-6
        repel_x /= repel_mag
        repel_y /= repel_mag

        vx = (
            0.24 * orient_x
            + 0.26 * curl_x * (0.8 + 0.3 * guidance_energy)
            + 0.24 * zone_vx * (0.65 + 0.35 * boundary_map + 0.18 * permeability_map)
            + 0.12 * wave_x * (0.7 + 0.4 * guidance_energy)
            + 0.14 * repel_x * (0.5 + 0.5 * np.maximum(0.0, guidance_density))
            + 0.08 * dominance
        ).astype(np.float32)
        vy = (
            0.24 * orient_y
            + 0.26 * curl_y * (0.8 + 0.3 * guidance_energy)
            + 0.24 * zone_vy * (0.65 + 0.35 * boundary_map + 0.18 * permeability_map)
            + 0.12 * wave_y * (0.7 + 0.4 * guidance_energy)
            + 0.14 * repel_y * (0.5 + 0.5 * np.maximum(0.0, guidance_density))
            + 0.08 * dominance
        ).astype(np.float32)

        mag = np.sqrt(vx * vx + vy * vy) + 1e-6
        vx /= mag
        vy /= mag
        speed = (
            0.46
            + 0.16 * tension
            + 0.10 * np.abs(guidance_energy)
            + 0.08 * boundary_map
            + 0.10 * permeability_map
            + 0.08 * np.maximum(0.0, role_map)
            - 0.10 * np.maximum(0.0, coverage - 0.4)
        ).astype(np.float32)
        np.clip(speed, 0.18, 1.25, out=speed)

        self._vx = _blur(vx).astype(np.float32)
        self._vy = _blur(vy).astype(np.float32)
        norm = np.sqrt(self._vx * self._vx + self._vy * self._vy) + 1e-6
        self._vx /= norm
        self._vy /= norm
        self._speed = _blur(speed).astype(np.float32)

    def _trace_streamline(self, state: CanvasState, rng: RandomLike) -> Stroke | None:
        if self._vx is None or self._vy is None or self._speed is None:
            return None

        start = state.choose_seed_point(rng, faction="neutral", agent_name=self.name)
        controls = self._control_profile(state, start)
        zone_role = state.sample_zone_role(start)
        points: list[Point] = [start]
        form_discipline = max(
            0.0,
            min(
                1.0,
                0.42 * controls["continuity"]
                + 0.30 * controls["anchoring"]
                + 0.16 * controls["openness"]
                - 0.18 * controls["overlap"]
                - 0.12 * controls["gesture_energy"],
            ),
        )

        vx, vy = self._sample_vector(state, start)
        heading = normalize((vx, vy))
        if heading == (0.0, 0.0):
            orient = normalize(state.sample_orientation(start))
            if orient != (0.0, 0.0):
                heading = orient
            else:
                angle = rng.uniform(0.0, math.tau)
                heading = (math.cos(angle), math.sin(angle))
        if rng.random() < 0.45:
            heading = (-heading[0], -heading[1])

        n_steps = max(
            24,
            min(
                128,
                int(
                    round(
                        rng.randint(30, 84)
                        * (
                            1.0
                            + 0.20 * controls["scale"]
                            + 0.22 * controls["gesture_energy"]
                            + 0.18 * controls["continuity"]
                            + 0.16 * controls["directional_stress"]
                            + 0.08 * form_discipline
                            - 0.12 * controls["overlap"]
                        )
                    )
                ),
            ),
        )
        step_mm = rng.uniform(6.5, 13.5) * (
            1.0
            + 0.14 * controls["scale"]
            + 0.12 * controls["directional_stress"]
            + 0.08 * controls["gesture_energy"]
            - 0.08 * form_discipline
            - 0.08 * controls["overlap"]
        )
        if zone_role == "reserve":
            step_mm *= 0.90
        elif zone_role in {"conduit", "tension"}:
            step_mm *= 1.04

        for _ in range(n_steps):
            point = points[-1]
            local = self._control_profile(state, point)
            territory = state.sample_territory(point)
            zone_role = territory.role if territory is not None else ""
            local_form = max(
                0.0,
                min(
                    1.0,
                    0.42 * local["continuity"]
                    + 0.30 * local["anchoring"]
                    + 0.16 * local["openness"]
                    - 0.18 * local["overlap"]
                    - 0.12 * local["gesture_energy"],
                ),
            )

            flow = normalize(self._sample_vector(state, point))
            orient = normalize(state.sample_orientation(point))
            speed = self._sample_speed(state, point)
            coverage_grad = state.sample_gradient(state.coverage, point)
            open_push = normalize((-coverage_grad[0], -coverage_grad[1]))
            if open_push == (0.0, 0.0):
                open_push = flow

            noise = normalize((rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)))
            if noise == (0.0, 0.0):
                noise = heading

            blend = (
                heading[0] * (0.34 + 0.22 * max(0.0, local["continuity"]))
                + flow[0] * (0.34 + 0.28 * max(0.0, local["directional_stress"]) + 0.18 * speed)
                + orient[0] * (0.12 + 0.10 * max(0.0, local["anchoring"]))
                + open_push[0] * (0.12 + 0.10 * max(0.0, local["openness"]))
                + noise[0] * (0.05 + (0.18 - 0.08 * local_form) * max(0.0, local["gesture_energy"]))
            )
            blend_y = (
                heading[1] * (0.34 + 0.22 * max(0.0, local["continuity"]))
                + flow[1] * (0.34 + 0.28 * max(0.0, local["directional_stress"]) + 0.18 * speed)
                + orient[1] * (0.12 + 0.10 * max(0.0, local["anchoring"]))
                + open_push[1] * (0.12 + 0.10 * max(0.0, local["openness"]))
                + noise[1] * (0.05 + (0.18 - 0.08 * local_form) * max(0.0, local["gesture_energy"]))
            )
            blend_vec = normalize((blend, blend_y))
            if blend_vec == (0.0, 0.0):
                blend_vec = heading

            if territory is not None:
                cx, cy = territory.centroid_mm
                radial = normalize((point[0] - cx, point[1] - cy))
                tangent = normalize((-radial[1], radial[0])) if radial != (0.0, 0.0) else blend_vec
                if zone_role == "reserve":
                    blend_vec = normalize(
                        (
                            blend_vec[0] * 0.78 + radial[0] * 0.22,
                            blend_vec[1] * 0.78 + radial[1] * 0.22,
                        )
                    )
                elif zone_role == "conduit":
                    blend_vec = normalize(
                        (
                            blend_vec[0] * 0.76 + tangent[0] * 0.24,
                            blend_vec[1] * 0.76 + tangent[1] * 0.24,
                        )
                    )
                elif zone_role == "anchor":
                    blend_vec = normalize(
                        (
                            blend_vec[0] * 0.74 + tangent[0] * (0.10 + 0.08 * local_form) - radial[0] * (0.16 + 0.10 * local_form),
                            blend_vec[1] * 0.74 + tangent[1] * (0.10 + 0.08 * local_form) - radial[1] * (0.16 + 0.10 * local_form),
                        )
                    )
                elif zone_role == "form":
                    blend_vec = normalize(
                        (
                            blend_vec[0] * 0.74 + tangent[0] * (0.12 + 0.10 * local_form) - radial[0] * (0.10 + 0.08 * local_form),
                            blend_vec[1] * 0.74 + tangent[1] * (0.12 + 0.10 * local_form) - radial[1] * (0.10 + 0.08 * local_form),
                        )
                    )
                elif zone_role == "tension":
                    blend_vec = normalize(
                        (
                            blend_vec[0] * 0.72 + tangent[0] * 0.18 + noise[0] * 0.10,
                            blend_vec[1] * 0.72 + tangent[1] * 0.18 + noise[1] * 0.10,
                        )
                    )

            if blend_vec == (0.0, 0.0):
                break
            heading = blend_vec
            next_step = step_mm * (0.82 + 0.30 * speed)
            next_point = self._bounded_step(point, heading, next_step)
            if math.hypot(next_point[0] - point[0], next_point[1] - point[1]) < 0.5:
                break
            if math.hypot(next_point[0] - points[0][0], next_point[1] - points[0][1]) > max(state.width_mm, state.height_mm) * 0.42:
                break
            if len(points) > 2 and math.hypot(next_point[0] - points[-2][0], next_point[1] - points[-2][1]) < 0.3:
                break
            if math.hypot(next_point[0] - point[0], next_point[1] - point[1]) >= self.config.brush_width_mm * 0.34:
                points.append(next_point)

        if len(points) < 4:
            return None

        filtered: list[Point] = [points[0]]
        for point in points[1:]:
            prev = filtered[-1]
            if math.hypot(point[0] - prev[0], point[1] - prev[1]) >= self.config.brush_width_mm * 0.42:
                filtered.append(point)
        if len(filtered) < 4:
            return None

        return Stroke(
            points=filtered,
            width_mm=self._stroke_width(
                rng,
                0.42 + 0.08 * controls["continuity"] + 0.08 * controls["directional_stress"],
                1.02 + 0.12 * controls["scale"] + 0.10 * controls["gesture_energy"],
            ),
            intensity=self._stroke_intensity(
                rng,
                0.52,
                1.02 + 0.12 * controls["gesture_energy"] + 0.10 * controls["directional_stress"],
            ),
            agent_name=self.name,
            faction=self.faction,
        )

    def _mm_to_grid(self, state: CanvasState, point: Point) -> tuple[int, int]:
        x = int((point[0] / max(1.0, state.width_mm)) * max(1, self._grid_w - 1))
        y = int((point[1] / max(1.0, state.height_mm)) * max(1, self._grid_h - 1))
        return (max(0, min(self._grid_w - 1, x)), max(0, min(self._grid_h - 1, y)))

    def _sample_vector(self, state: CanvasState, point: Point) -> Point:
        if self._vx is None or self._vy is None:
            return (0.0, 0.0)
        gx, gy = self._mm_to_grid(state, point)
        return (float(self._vx[gy, gx]), float(self._vy[gy, gx]))

    def _sample_speed(self, state: CanvasState, point: Point) -> float:
        if self._speed is None:
            return 0.5
        gx, gy = self._mm_to_grid(state, point)
        return float(self._speed[gy, gx])
