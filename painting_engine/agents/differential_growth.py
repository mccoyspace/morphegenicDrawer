from __future__ import annotations

import math

from ..config import EngineConfig, Faction
from ..geometry import normalize
from ..randomness import RandomLike
from ..state import CanvasState
from ..types import Point, Stroke
from .base import BaseAgent


class DifferentialGrowthAgent(BaseAgent):
    """Chain-relaxation lines inspired by differential growth."""

    def __init__(self, name: str, faction: Faction, config: EngineConfig) -> None:
        super().__init__(name=name, faction=faction, config=config)
        self._canvas_key: tuple[int, int] | None = None
        self._chains: list[list[Point]] = []
        self._chain_meta: list[dict[str, object]] = []

    def phase_weight(self, phase: str, turn: int, total_turns: int) -> float:
        weights = {
            "seed": 0.80,
            "grow": 1.00,
            "disrupt": 0.42,
            "resolve": 0.70,
        }
        return weights.get(phase, 0.8)

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        self._ensure_initialized(state, rng)

        proposals: list[Stroke] = []
        for _ in range(max(1, count)):
            if not self._chains:
                break
            idx = rng.randint(0, len(self._chains) - 1)
            chain = self._chains[idx]
            meta = self._chain_meta[idx]
            chain = self._relax_chain(chain, meta, state, rng, iterations=2)
            self._chains[idx] = chain
            meta["anchor"] = self._chain_centroid(chain)

            stroke = self._emit_segment(chain, meta, state, rng)
            if stroke is not None:
                proposals.append(stroke)

        center_controls = self._control_profile(state, (state.width_mm * 0.5, state.height_mm * 0.5))
        spawn_prob = 0.06 + 0.04 * center_controls["branching"] + 0.02 * center_controls["scale"]
        if len(self._chains) < 18 and rng.random() < max(0.01, min(0.18, spawn_prob)):
            self._spawn_chain(state, rng)
        return proposals

    def _ensure_initialized(self, state: CanvasState, rng: RandomLike) -> None:
        key = (int(state.width_mm), int(state.height_mm))
        if self._canvas_key == key and self._chains:
            return

        self._canvas_key = key
        self._chains = []
        self._chain_meta = []
        n = max(4, min(14, int((state.width_mm * state.height_mm) / (600.0 * 600.0)) + 3))
        for _ in range(n):
            self._spawn_chain(state, rng)

    def _spawn_chain(self, state: CanvasState, rng: RandomLike) -> None:
        center = state.choose_seed_point(rng, faction="order", agent_name=self.name)
        controls = self._control_profile(state, center)
        form_discipline = max(
            0.0,
            min(
                1.0,
                0.36 * controls["continuity"]
                + 0.28 * controls["openness"]
                + 0.20 * controls["anchoring"]
                - 0.20 * controls["gesture_energy"]
                - 0.18 * controls["directional_stress"]
                - 0.18 * controls["overlap"],
            ),
        )
        canvas_center = (state.width_mm * 0.5, state.height_mm * 0.5)
        center_pull = max(0.0, min(0.30, 0.14 + 0.18 * form_discipline))
        center = state.clamp_point(
            (
                center[0] * (1.0 - center_pull) + canvas_center[0] * center_pull,
                center[1] * (1.0 - center_pull) + canvas_center[1] * center_pull,
            )
        )
        radius = rng.uniform(24.0, 90.0) * (1.0 + 0.18 * controls["scale"] + 0.10 * controls["openness"])
        nodes = rng.randint(18, 42)
        shape_emphasis = max(
            0.0,
            min(
                1.0,
                0.34 * controls["continuity"]
                + 0.26 * controls["openness"]
                + 0.18 * controls["anchoring"]
                - 0.22 * controls["overlap"],
            ),
        )
        wobble = rng.uniform(0.05, 0.32) * (1.0 + 0.24 * controls["directional_stress"] - 0.18 * shape_emphasis)
        major = radius * (1.0 + 0.34 * form_discipline)
        minor = radius * max(0.42, 1.0 - 0.26 * form_discipline)
        orient = normalize(state.sample_orientation(center))
        if orient != (0.0, 0.0):
            base_angle = math.atan2(orient[1], orient[0]) + rng.uniform(-0.18, 0.18) * (1.0 - 0.65 * form_discipline)
        else:
            base_angle = rng.uniform(0.0, math.tau)
        cos_a = math.cos(base_angle)
        sin_a = math.sin(base_angle)
        closure_drive = max(
            0.18,
            min(
                0.92,
                0.50
                + 0.22 * controls["continuity"]
                + 0.18 * controls["openness"]
                + 0.14 * controls["anchoring"]
                - 0.16 * controls["gesture_energy"]
                - 0.14 * controls["directional_stress"],
            ),
        )
        growth_pressure = max(
            0.06,
            min(
                0.82,
                0.18
                + 0.24 * controls["branching"]
                + 0.18 * controls["scale"]
                + 0.16 * controls["density"]
                + 0.10 * controls["directional_stress"]
                - 0.10 * controls["openness"],
            ),
        )
        buckling = max(
            0.02,
            min(
                0.86,
                0.16
                + 0.26 * controls["directional_stress"]
                + 0.18 * controls["gesture_energy"]
                + 0.14 * controls["branching"]
                - 0.18 * controls["continuity"]
                - 0.10 * controls["anchoring"],
            ),
        )
        closed = rng.random() < closure_drive

        chain: list[Point] = []
        phase = rng.uniform(0.0, math.tau)
        if closed:
            for i in range(nodes):
                t = (i / nodes) * math.tau
                ripple = 1.0 + wobble * math.sin(3.0 * t + phase) * (1.0 - 0.55 * form_discipline) * (1.0 + 0.35 * buckling)
                ex = major * ripple * math.cos(t)
                ey = minor * ripple * math.sin(t)
                x = center[0] + ex * cos_a - ey * sin_a
                y = center[1] + ex * sin_a + ey * cos_a
                chain.append(state.clamp_point((x, y)))
        else:
            nodes = max(12, min(nodes, 34))
            span = radius * (1.9 + 0.48 * controls["scale"] + 0.44 * growth_pressure)
            arc_height = radius * (0.44 + 0.34 * buckling + 0.18 * controls["branching"])
            for i in range(nodes):
                u = i / max(1, nodes - 1)
                along = (u - 0.5) * span
                bow = math.sin(u * math.pi) * arc_height
                ripple = math.sin((u * math.pi * 2.0) + phase) * arc_height * 0.18 * (0.35 + buckling)
                ex = along
                ey = bow + ripple
                x = center[0] + ex * cos_a - ey * sin_a
                y = center[1] + ex * sin_a + ey * cos_a
                chain.append(state.clamp_point((x, y)))

        self._chains.append(chain)
        self._chain_meta.append(
            {
                "closed": closed,
                "pressure": growth_pressure,
                "buckling": buckling,
                "anchor": center,
                "head_anchor": chain[0],
                "tail_anchor": chain[-1],
            }
        )

    def _relax_chain(
        self,
        chain: list[Point],
        meta: dict[str, object],
        state: CanvasState,
        rng: RandomLike,
        iterations: int,
    ) -> list[Point]:
        if len(chain) < 4:
            return chain

        points = chain[:]
        closed = bool(meta.get("closed", True))
        base_pressure = float(meta.get("pressure", 0.18))
        buckling = float(meta.get("buckling", 0.18))
        head_anchor = tuple(meta.get("head_anchor", points[0]))
        tail_anchor = tuple(meta.get("tail_anchor", points[-1]))

        for _ in range(iterations):
            new_points: list[Point] = []
            n = len(points)
            centroid = self._chain_centroid(points)

            for i in range(n):
                p = points[i]
                controls = self._control_profile(state, p)
                continuity = controls["continuity"]
                overlap = controls["overlap"]
                openness = controls["openness"]
                directional_stress = controls["directional_stress"]
                anchoring = controls["anchoring"]
                shape_emphasis = max(
                    0.0,
                    min(
                        1.0,
                        0.34 * continuity + 0.24 * openness + 0.18 * anchoring - 0.22 * overlap,
                    ),
                )

                if not closed and i == 0:
                    next_p = points[i + 1]
                    tangent = normalize((next_p[0] - p[0], next_p[1] - p[1]))
                    drift = (
                        0.42 * (head_anchor[0] - p[0]) + 0.12 * tangent[0],
                        0.42 * (head_anchor[1] - p[1]) + 0.12 * tangent[1],
                    )
                    new_points.append(state.clamp_point((p[0] + drift[0], p[1] + drift[1])))
                    continue
                if not closed and i == n - 1:
                    prev_p = points[i - 1]
                    tangent = normalize((p[0] - prev_p[0], p[1] - prev_p[1]))
                    drift = (
                        0.42 * (tail_anchor[0] - p[0]) + 0.12 * tangent[0],
                        0.42 * (tail_anchor[1] - p[1]) + 0.12 * tangent[1],
                    )
                    new_points.append(state.clamp_point((p[0] + drift[0], p[1] + drift[1])))
                    continue

                prev_p = points[(i - 1) % n] if closed else points[i - 1]
                next_p = points[(i + 1) % n] if closed else points[i + 1]
                repel_r = max(
                    8.0,
                    self.config.brush_width_mm * 7.0 * (1.0 + 0.18 * openness - 0.16 * overlap),
                )

                attraction = (
                    0.5 * (prev_p[0] + next_p[0]) - p[0],
                    0.5 * (prev_p[1] + next_p[1]) - p[1],
                )

                rep = (0.0, 0.0)
                j = 0
                while j < n:
                    if abs(j - i) <= 2 or (closed and abs(j - i) >= n - 2):
                        j += 1
                        continue
                    q = points[j]
                    dx = p[0] - q[0]
                    dy = p[1] - q[1]
                    d = math.hypot(dx, dy)
                    if 1e-6 < d < repel_r:
                        w = (repel_r - d) / repel_r
                        rep = (rep[0] + (dx / d) * w, rep[1] + (dy / d) * w)
                    j += 1

                cov_grad = normalize(state.sample_gradient(state.coverage, p))
                ten_grad = normalize(state.sample_gradient(state.tension, p))
                jitter_sigma = max(0.06, 0.28 + 0.10 * directional_stress - 0.10 * continuity - 0.12 * shape_emphasis)
                jitter = (rng.gauss(0.0, jitter_sigma), rng.gauss(0.0, jitter_sigma))
                tangent = normalize((next_p[0] - prev_p[0], next_p[1] - prev_p[1]))
                if tangent == (0.0, 0.0):
                    tangent = (1.0, 0.0)
                if closed:
                    outward = normalize((p[0] - centroid[0], p[1] - centroid[1]))
                else:
                    outward = (-tangent[1], tangent[0])
                    to_center = (p[0] - centroid[0], p[1] - centroid[1])
                    if outward[0] * to_center[0] + outward[1] * to_center[1] < 0.0:
                        outward = (-outward[0], -outward[1])
                local_pressure = base_pressure * max(0.0, 0.65 + 0.18 * state.sample_tension(p) + 0.16 * controls["branching"])
                pressure_vec = (
                    outward[0] * local_pressure * (0.34 + 0.22 * buckling + 0.12 * directional_stress),
                    outward[1] * local_pressure * (0.34 + 0.22 * buckling + 0.12 * directional_stress),
                )
                attract_w = 0.34 + 0.12 * continuity + 0.08 * shape_emphasis
                rep_w = 1.04 + 0.14 * overlap - 0.10 * openness

                vx = (
                    attract_w * attraction[0]
                    + rep_w * rep[0]
                    + pressure_vec[0]
                    + 0.20 * cov_grad[0]
                    + 0.26 * ten_grad[0]
                    + 0.16 * jitter[0]
                )
                vy = (
                    attract_w * attraction[1]
                    + rep_w * rep[1]
                    + pressure_vec[1]
                    + 0.20 * cov_grad[1]
                    + 0.26 * ten_grad[1]
                    + 0.16 * jitter[1]
                )
                new_points.append(state.clamp_point((p[0] + vx, p[1] + vy)))

            points = self._subdivide(points=new_points, state=state, rng=rng, closed=closed, pressure=base_pressure)
            if len(points) > 340:
                stride = max(2, int(len(points) / 260))
                points = [points[k] for k in range(0, len(points), stride)]

        return points

    def _subdivide(
        self,
        points: list[Point],
        state: CanvasState,
        rng: RandomLike,
        closed: bool,
        pressure: float,
    ) -> list[Point]:
        if len(points) < 3:
            return points
        out: list[Point] = []
        seg_max = max(12.0, self.config.brush_width_mm * 8.0 / max(0.72, 1.0 + 0.42 * pressure))
        n = len(points)
        limit = n if closed else n - 1
        for i in range(limit):
            p0 = points[i]
            p1 = points[(i + 1) % n] if closed else points[i + 1]
            out.append(p0)
            d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if d > seg_max:
                mid = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
                tang = normalize((p1[0] - p0[0], p1[1] - p0[1]))
                normal = (-tang[1], tang[0]) if tang != (0.0, 0.0) else (0.0, 0.0)
                amp = rng.gauss(0.0, d * (0.06 + 0.04 * pressure))
                m2 = state.clamp_point((mid[0] + normal[0] * amp, mid[1] + normal[1] * amp))
                out.append(m2)
        if not closed:
            out.append(points[-1])
        return out

    def _emit_segment(
        self,
        chain: list[Point],
        meta: dict[str, object],
        state: CanvasState,
        rng: RandomLike,
    ) -> Stroke | None:
        if len(chain) < 8:
            return None
        n = len(chain)
        closed = bool(meta.get("closed", True))
        pressure = float(meta.get("pressure", 0.18))
        controls = self._control_profile(state, chain[0])
        shape_emphasis = max(
            0.0,
            min(
                1.0,
                0.34 * controls["continuity"]
                + 0.24 * controls["openness"]
                + 0.16 * controls["anchoring"]
                - 0.22 * controls["overlap"],
            ),
        )
        window = min(
            n,
            max(
                8,
                int(
                    round(
                        rng.randint(10, 42)
                        * (1.0 + 0.16 * controls["scale"] + 0.14 * controls["continuity"] + 0.10 * shape_emphasis)
                    )
                ),
            ),
        )
        start_limit = n - 1 if closed else max(0, n - window)
        start = rng.randint(0, max(0, start_limit))
        points: list[Point] = []
        for i in range(window):
            idx = (start + i) % n if closed else min(n - 1, start + i)
            points.append(state.clamp_point(chain[idx]))
        if len(points) < 3:
            return None

        filtered: list[Point] = [points[0]]
        for p in points[1:]:
            q = filtered[-1]
            if math.hypot(p[0] - q[0], p[1] - q[1]) >= 0.7:
                filtered.append(p)
        if len(filtered) < 3:
            return None

        return Stroke(
            points=filtered,
            width_mm=self._stroke_width(
                rng,
                0.54 + 0.08 * controls["overlap"] + 0.08 * pressure,
                1.26 + 0.12 * controls["scale"] + 0.18 * pressure,
            ),
            intensity=self._stroke_intensity(
                rng,
                0.56 + 0.04 * pressure,
                1.06 + 0.08 * controls["continuity"] + 0.10 * pressure,
            ),
            agent_name=self.name,
            faction=self.faction,
        )

    def _chain_centroid(self, chain: list[Point]) -> Point:
        if not chain:
            return (0.0, 0.0)
        sx = 0.0
        sy = 0.0
        for x, y in chain:
            sx += x
            sy += y
        return (sx / len(chain), sy / len(chain))
