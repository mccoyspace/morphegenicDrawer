from __future__ import annotations

import math

import numpy as np

from ..config import EngineConfig, Faction
from ..randomness import RandomLike
from ..state import CanvasState
from ..types import Point, Stroke
from .base import BaseAgent


class PhysarumAgent(BaseAgent):
    """Trail-network generator inspired by Physarum transport behavior."""

    def __init__(self, name: str, faction: Faction, config: EngineConfig) -> None:
        super().__init__(name=name, faction=faction, config=config)
        self._canvas_key: tuple[int, int] | None = None
        self._grid: np.ndarray | None = None
        self._conductivity: np.ndarray | None = None
        self._walkers: list[list[float]] = []
        self._sources: list[tuple[float, float, float, float]] = []

    def phase_weight(self, phase: str, turn: int, total_turns: int) -> float:
        weights = {
            "seed": 0.66,
            "grow": 1.00,
            "disrupt": 0.78,
            "resolve": 0.52,
        }
        return weights.get(phase, 0.8)

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        self._ensure_initialized(state, rng)

        proposals: list[Stroke] = []
        for _ in range(max(1, count)):
            stroke = self._trace_from_walker(state, rng)
            if stroke is not None:
                proposals.append(stroke)

        self._diffuse_and_decay()
        return proposals

    def _ensure_initialized(self, state: CanvasState, rng: RandomLike) -> None:
        key = (int(state.width_mm), int(state.height_mm))
        if self._canvas_key == key and self._grid is not None and self._walkers:
            return

        self._canvas_key = key
        grid_w = max(120, min(420, int(state.width_mm / 9.0)))
        grid_h = max(120, min(420, int(state.height_mm / 9.0)))
        self._grid = np.zeros((grid_h, grid_w), dtype=np.float32)
        self._conductivity = np.zeros((grid_h, grid_w), dtype=np.float32)
        self._walkers = []
        self._sources = []

        count = int((state.width_mm * state.height_mm) / (130.0 * 130.0))
        count = max(180, min(1500, count))

        controls = self._control_profile(state, (state.width_mm * 0.5, state.height_mm * 0.5))
        attract_count = max(3, min(8, int(round(4 + 2.2 * controls["anchoring"] + 1.6 * controls["branching"]))))
        repel_count = max(1, min(4, int(round(1 + 1.2 * controls["openness"] + 0.8 * controls["directional_stress"]))))

        for _ in range(attract_count):
            point_mm = state.choose_seed_point(rng, faction="order", agent_name=self.name)
            gx, gy = self._mm_to_grid(state, point_mm)
            strength = rng.uniform(0.7, 1.4) * (1.0 + 0.16 * controls["anchoring"])
            self._sources.append((gx, gy, strength, 1.0))

        for _ in range(repel_count):
            point_mm = state.choose_seed_point(rng, faction="chaos", agent_name=self.name)
            gx, gy = self._mm_to_grid(state, point_mm)
            strength = rng.uniform(0.4, 1.0) * (1.0 + 0.12 * controls["openness"])
            self._sources.append((gx, gy, strength, -1.0))

        source_targets = [src for src in self._sources if src[3] > 0.0]
        if not source_targets:
            source_targets = [(0.5 * (grid_w - 1), 0.5 * (grid_h - 1), 1.0, 1.0)]

        for idx in range(count):
            target = source_targets[idx % len(source_targets)]
            ang = rng.uniform(0.0, math.tau)
            radius = max(
                2.0,
                rng.gauss(
                    min(grid_w, grid_h) * (0.12 + 0.02 * controls["scale"]),
                    min(grid_w, grid_h) * (0.06 + 0.02 * controls["gesture_energy"]),
                ),
            )
            x = max(0.0, min(grid_w - 1.0, target[0] + radius * math.cos(ang)))
            y = max(0.0, min(grid_h - 1.0, target[1] + radius * math.sin(ang)))
            heading = math.atan2(target[1] - y, target[0] - x) + rng.uniform(-0.9, 0.9)
            self._walkers.append([x, y, heading])

    def _trace_from_walker(self, state: CanvasState, rng: RandomLike) -> Stroke | None:
        if self._grid is None or self._conductivity is None or not self._walkers:
            return None

        idx = rng.randint(0, len(self._walkers) - 1)
        x, y, heading = self._walkers[idx]
        h, w = self._grid.shape
        origin_mm = self._grid_to_mm(state, x, y)
        controls = self._control_profile(state, origin_mm)

        trail_follow = max(
            0.0,
            min(
                1.0,
                0.48 + 0.24 * controls["continuity"] + 0.18 * controls["anchoring"] + 0.12 * controls["overlap"],
            ),
        )
        source_pull = max(
            0.0,
            min(
                1.0,
                0.34 + 0.24 * controls["anchoring"] + 0.16 * controls["branching"] + 0.10 * controls["scale"],
            ),
        )
        avoidance = max(
            0.0,
            min(1.0, 0.20 + 0.24 * controls["openness"] + 0.16 * controls["directional_stress"]),
        )

        sensor_dist = rng.uniform(2.0, 4.6) * (1.0 + 0.10 * controls["scale"])
        sensor_angle = rng.uniform(0.45, 0.78) * (1.0 + 0.14 * controls["gesture_energy"])
        turn_angle = rng.uniform(0.16, 0.34) * (1.0 + 0.18 * controls["directional_stress"] - 0.10 * controls["continuity"])
        step_size = rng.uniform(1.0, 2.4) * (1.0 + 0.12 * controls["scale"] + 0.12 * controls["gesture_energy"])
        n_steps = max(20, int(round(rng.randint(26, 90) * (1.0 + 0.18 * controls["density"] + 0.12 * controls["scale"]))))

        points: list[Point] = []
        for _ in range(n_steps):
            f = self._sense(self._grid, self._conductivity, x, y, heading, sensor_dist, trail_follow)
            l = self._sense(self._grid, self._conductivity, x, y, heading + sensor_angle, sensor_dist, trail_follow)
            r = self._sense(self._grid, self._conductivity, x, y, heading - sensor_angle, sensor_dist, trail_follow)
            f += source_pull * self._source_scalar(x + math.cos(heading) * sensor_dist, y + math.sin(heading) * sensor_dist, avoidance)
            l += source_pull * self._source_scalar(
                x + math.cos(heading + sensor_angle) * sensor_dist,
                y + math.sin(heading + sensor_angle) * sensor_dist,
                avoidance,
            )
            r += source_pull * self._source_scalar(
                x + math.cos(heading - sensor_angle) * sensor_dist,
                y + math.sin(heading - sensor_angle) * sensor_dist,
                avoidance,
            )

            if l > f and l > r:
                heading += turn_angle
            elif r > f and r > l:
                heading -= turn_angle
            else:
                heading += rng.gauss(0.0, 0.08)

            src_vec, src_strength = self._source_vector(x, y, avoidance)
            if src_strength > 1e-6:
                target_angle = math.atan2(src_vec[1], src_vec[0])
                delta = self._wrap_angle(target_angle - heading)
                heading += delta * min(0.38, source_pull * src_strength)

            x += math.cos(heading) * step_size
            y += math.sin(heading) * step_size

            bounced = False
            if x <= 1.0 or x >= w - 2.0:
                heading = math.pi - heading
                x = max(1.0, min(w - 2.0, x))
                bounced = True
            if y <= 1.0 or y >= h - 2.0:
                heading = -heading
                y = max(1.0, min(h - 2.0, y))
                bounced = True
            if bounced:
                heading += rng.gauss(0.0, 0.2)

            ix = int(round(x))
            iy = int(round(y))
            deposit = 1.0 + 0.18 * controls["density"] + 0.12 * controls["overlap"] + 0.12 * trail_follow
            deposit = max(0.3, deposit)
            self._grid[iy, ix] = min(12.0, self._grid[iy, ix] + deposit)
            self._conductivity[iy, ix] = min(18.0, self._conductivity[iy, ix] + deposit * (0.44 + 0.38 * trail_follow))
            points.append(self._grid_to_mm(state, x, y))

        self._walkers[idx] = [x, y, heading]
        if len(points) < 4:
            return None

        filtered: list[Point] = [points[0]]
        for p in points[1:]:
            q = filtered[-1]
            if math.hypot(p[0] - q[0], p[1] - q[1]) >= 0.8:
                filtered.append(p)
        if len(filtered) < 3:
            return None

        return Stroke(
            points=filtered,
            width_mm=self._stroke_width(
                rng,
                0.50 + 0.06 * controls["density"] + 0.06 * trail_follow,
                1.10 + 0.10 * controls["scale"] + 0.10 * trail_follow,
            ),
            intensity=self._stroke_intensity(
                rng,
                0.58,
                1.04 + 0.10 * controls["gesture_energy"] + 0.08 * trail_follow,
            ),
            agent_name=self.name,
            faction=self.faction,
        )

    def _sense(
        self,
        field: np.ndarray,
        conductivity: np.ndarray,
        x: float,
        y: float,
        angle: float,
        dist: float,
        trail_follow: float,
    ) -> float:
        sx = x + math.cos(angle) * dist
        sy = y + math.sin(angle) * dist
        h, w = field.shape
        ix = int(max(0, min(w - 1, round(sx))))
        iy = int(max(0, min(h - 1, round(sy))))
        return float(field[iy, ix] + conductivity[iy, ix] * (0.36 + 0.52 * trail_follow))

    def _source_scalar(self, x: float, y: float, avoidance: float) -> float:
        total = 0.0
        for sx, sy, strength, sign in self._sources:
            dx = sx - x
            dy = sy - y
            dist = math.hypot(dx, dy) + 1e-6
            weight = strength / (1.0 + 0.18 * dist)
            if sign > 0.0:
                total += weight
            else:
                total -= weight * (0.55 + 0.45 * avoidance)
        return total

    def _source_vector(self, x: float, y: float, avoidance: float) -> tuple[Point, float]:
        vx = 0.0
        vy = 0.0
        total = 0.0
        for sx, sy, strength, sign in self._sources:
            dx = sx - x
            dy = sy - y
            dist = math.hypot(dx, dy) + 1e-6
            weight = strength / (1.0 + 0.12 * dist)
            if sign > 0.0:
                vx += (dx / dist) * weight
                vy += (dy / dist) * weight
                total += weight
            else:
                repel = weight * (0.55 + 0.45 * avoidance)
                vx -= (dx / dist) * repel
                vy -= (dy / dist) * repel
                total += repel
        mag = math.hypot(vx, vy)
        if mag <= 1e-6:
            return (0.0, 0.0), 0.0
        return (vx / mag, vy / mag), min(1.0, total / max(1.0, len(self._sources)))

    def _diffuse_and_decay(self) -> None:
        if self._grid is None or self._conductivity is None:
            return
        g = self._grid
        c = self._conductivity
        blur_g = (
            g
            + np.roll(g, 1, axis=0)
            + np.roll(g, -1, axis=0)
            + np.roll(g, 1, axis=1)
            + np.roll(g, -1, axis=1)
            + np.roll(np.roll(g, 1, axis=0), 1, axis=1)
            + np.roll(np.roll(g, 1, axis=0), -1, axis=1)
            + np.roll(np.roll(g, -1, axis=0), 1, axis=1)
            + np.roll(np.roll(g, -1, axis=0), -1, axis=1)
        ) / 9.0
        blur_c = (
            c
            + np.roll(c, 1, axis=0)
            + np.roll(c, -1, axis=0)
            + np.roll(c, 1, axis=1)
            + np.roll(c, -1, axis=1)
            + np.roll(np.roll(c, 1, axis=0), 1, axis=1)
            + np.roll(np.roll(c, 1, axis=0), -1, axis=1)
            + np.roll(np.roll(c, -1, axis=0), 1, axis=1)
            + np.roll(np.roll(c, -1, axis=0), -1, axis=1)
        ) / 9.0
        next_c = np.clip(np.maximum(blur_c * 0.992, c * 0.96 + g * 0.05), 0.0, 18.0).astype(np.float32)
        next_g = np.clip((blur_g * 0.86 + next_c * 0.12) * 0.975, 0.0, 12.0).astype(np.float32)
        prune_mask = next_c < 0.20
        reinforce_mask = next_c > 1.60
        next_g[prune_mask] *= 0.58
        next_g[reinforce_mask] = np.maximum(next_g[reinforce_mask], next_c[reinforce_mask] * 0.22)
        self._grid = next_g
        self._conductivity = next_c

    def _grid_to_mm(self, state: CanvasState, gx: float, gy: float) -> Point:
        if self._grid is None:
            return (0.0, 0.0)
        h, w = self._grid.shape
        x = (gx / max(1.0, w - 1)) * state.width_mm
        y = (gy / max(1.0, h - 1)) * state.height_mm
        return state.clamp_point((x, y))

    def _mm_to_grid(self, state: CanvasState, point_mm: Point) -> tuple[float, float]:
        if self._grid is None:
            return (0.0, 0.0)
        h, w = self._grid.shape
        gx = (point_mm[0] / max(1.0, state.width_mm)) * max(1.0, w - 1)
        gy = (point_mm[1] / max(1.0, state.height_mm)) * max(1.0, h - 1)
        return gx, gy

    def _wrap_angle(self, angle: float) -> float:
        while angle <= -math.pi:
            angle += math.tau
        while angle > math.pi:
            angle -= math.tau
        return angle
