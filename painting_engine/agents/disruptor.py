from __future__ import annotations

import math

from ..geometry import normalize, rotate
from ..randomness import RandomLike
from ..state import CanvasState
from ..types import Point, Stroke
from .base import BaseAgent


class DisruptorAgent(BaseAgent):
    """Chaos faction: cross-grain strokes that interrupt established flow."""

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        proposals: list[Stroke] = []

        for _ in range(count):
            start = state.choose_seed_point(rng, faction="chaos")
            points = self._trace_disruptor_path(start, state, rng)
            if len(points) < 3:
                continue
            proposals.append(
                Stroke(
                    points=points,
                    width_mm=self._stroke_width(rng, 0.9, 1.7),
                    intensity=self._stroke_intensity(rng, 0.80, 1.30),
                    agent_name=self.name,
                    faction=self.faction,
                )
            )

        return proposals

    def _trace_disruptor_path(self, start: Point, state: CanvasState, rng: RandomLike) -> list[Point]:
        points: list[Point] = [start]
        controls = self._control_profile(state, start)
        form_discipline = max(
            0.0,
            0.40 * controls["continuity"]
            + 0.30 * controls["openness"]
            + 0.22 * controls["anchoring"]
            - 0.20 * controls["gesture_energy"]
            - 0.18 * controls["directional_stress"]
            - 0.16 * controls["overlap"],
        )
        n_steps = max(
            7,
            int(
                self._point_count(rng)
                * (0.75 + 0.14 * controls["scale"] + 0.10 * controls["openness"])
                * (1.0 - 0.24 * min(1.0, form_discipline))
            ),
        )
        step_mm = self._random_step(rng) * (
            1.25
            + 0.18 * controls["scale"]
            + 0.10 * controls["gesture_energy"]
            - 0.14 * min(1.0, form_discipline)
        )

        orient = normalize(state.sample_orientation(start))
        if orient == (0.0, 0.0):
            angle = rng.uniform(0.0, math.tau)
            heading = (math.cos(angle), math.sin(angle))
        else:
            heading = rotate(orient, math.pi * 0.5 + rng.uniform(-0.35, 0.35))

        kink_interval = max(
            3,
            int(round(rng.randint(4, 9) * (1.0 + 0.18 * controls["continuity"] - 0.20 * controls["directional_stress"]))),
        )

        for i in range(n_steps):
            current = points[-1]
            tension_grad = normalize(state.sample_gradient(state.tension, current))
            coverage_grad = normalize(state.sample_gradient(state.coverage, current))
            orient = normalize(state.sample_orientation(current))

            if orient != (0.0, 0.0):
                cross = rotate(orient, math.pi * 0.5)
            else:
                cross = heading

            if i % kink_interval == 0:
                heading = rotate(
                    heading,
                    rng.uniform(-1.1, 1.1)
                    * (1.0 + 0.16 * controls["directional_stress"] - 0.30 * min(1.0, form_discipline)),
                )

            noise = normalize((rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)))
            cross_w = 0.25 * (1.0 - 0.45 * min(1.0, form_discipline))
            noise_w = 0.10 * (1.0 - 0.55 * min(1.0, form_discipline))
            tension_w = 0.20 + 0.08 * min(1.0, form_discipline)
            vx = (
                0.35 * heading[0]
                + cross_w * cross[0]
                + tension_w * tension_grad[0]
                + 0.10 * coverage_grad[0]
                + noise_w * noise[0]
            )
            vy = (
                0.35 * heading[1]
                + cross_w * cross[1]
                + tension_w * tension_grad[1]
                + 0.10 * coverage_grad[1]
                + noise_w * noise[1]
            )

            heading = normalize((vx, vy))
            if heading == (0.0, 0.0):
                heading = noise

            nxt = self._bounded_step(current, heading, step_mm)
            if math.hypot(nxt[0] - current[0], nxt[1] - current[1]) < 0.2:
                break
            points.append(nxt)

        return points
