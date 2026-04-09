from __future__ import annotations

import math

from ..geometry import normalize
from ..randomness import RandomLike
from ..state import CanvasState
from ..types import Point, Stroke
from .base import BaseAgent


class GestureAgent(BaseAgent):
    """Neutral faction: expressive gestural strokes guided by a synthetic flow field."""

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        proposals: list[Stroke] = []

        for _ in range(count):
            start = state.choose_seed_point(rng, faction="neutral", agent_name=self.name)
            controls = self._control_profile(state, start)
            points = self._trace_gesture_path(start, state, rng, controls=controls)
            if len(points) < 3:
                continue
            proposals.append(
                Stroke(
                    points=points,
                    width_mm=self._stroke_width(
                        rng,
                        0.62 + 0.08 * controls["continuity"],
                        1.46 + 0.14 * controls["scale"] + 0.10 * controls["gesture_energy"],
                    ),
                    intensity=self._stroke_intensity(
                        rng,
                        0.62,
                        1.18 + 0.10 * controls["gesture_energy"] + 0.06 * controls["directional_stress"],
                    ),
                    agent_name=self.name,
                    faction=self.faction,
                )
            )

        return proposals

    def _trace_gesture_path(
        self,
        start: Point,
        state: CanvasState,
        rng: RandomLike,
        *,
        controls: dict[str, float],
    ) -> list[Point]:
        points: list[Point] = [start]
        form_discipline = max(
            0.0,
            min(
                1.0,
                0.34 * controls["continuity"]
                + 0.24 * controls["anchoring"]
                + 0.18 * controls["openness"]
                - 0.22 * controls["gesture_energy"]
                - 0.18 * controls["directional_stress"]
                - 0.10 * controls["overlap"],
            ),
        )
        n_steps = max(
            8,
            int(
                round(
                    self._point_count(rng)
                    * (
                        0.82
                        + 0.18 * controls["gesture_energy"]
                        + 0.12 * controls["scale"]
                        + 0.08 * controls["continuity"]
                    )
                )
            ),
        )
        step_mm = self._random_step(rng) * (
            1.02
            + 0.12 * controls["scale"]
            + 0.14 * controls["gesture_energy"]
            + 0.08 * controls["directional_stress"]
            - 0.08 * form_discipline
        )

        phase1 = rng.uniform(0.0, math.tau)
        phase2 = rng.uniform(0.0, math.tau)
        phase3 = rng.uniform(0.0, math.tau)
        fx = rng.uniform(0.0045, 0.010) * (1.0 + 0.18 * controls["directional_stress"] - 0.08 * controls["continuity"])
        fy = rng.uniform(0.0040, 0.009) * (1.0 + 0.16 * controls["directional_stress"] - 0.08 * controls["continuity"])
        fxy = rng.uniform(0.0020, 0.0055) * (1.0 + 0.12 * controls["gesture_energy"] - 0.06 * controls["anchoring"])
        center = (state.width_mm * 0.5, state.height_mm * 0.5)

        for i in range(n_steps):
            current = points[-1]
            local = self._control_profile(state, current)
            local_form = max(
                0.0,
                min(
                    1.0,
                    0.32 * local["continuity"]
                    + 0.22 * local["anchoring"]
                    + 0.16 * local["openness"]
                    - 0.22 * local["gesture_energy"]
                    - 0.16 * local["directional_stress"],
                ),
            )
            x, y = current

            osc = (
                math.sin(x * fx + phase1)
                + math.cos(y * fy + phase2)
                + (0.40 + 0.15 * local["gesture_energy"]) * math.sin((x + y) * fxy + phase3)
                + (0.18 + 0.10 * local["directional_stress"]) * math.cos(i * 0.24 + phase2)
            )
            base_angle = osc * math.pi * (0.42 + 0.10 * local["directional_stress"] + 0.08 * local["gesture_energy"])
            flow_vec = (math.cos(base_angle), math.sin(base_angle))

            tension_grad = normalize(state.sample_gradient(state.tension, current))
            orient = normalize(state.sample_orientation(current))
            random_vec = normalize((rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)))
            center_vec = normalize((center[0] - current[0], center[1] - current[1]))

            if orient == (0.0, 0.0):
                orient = flow_vec

            vx = (
                (0.32 + 0.12 * local["gesture_energy"] + 0.06 * local["directional_stress"]) * flow_vec[0]
                + (0.18 + 0.06 * local["directional_stress"]) * tension_grad[0]
                + (0.18 + 0.12 * local["continuity"] + 0.08 * local["anchoring"]) * orient[0]
                + (0.06 + 0.14 * local["gesture_energy"] - 0.08 * local_form) * random_vec[0]
                + (0.04 + 0.10 * local_form) * center_vec[0]
            )
            vy = (
                (0.32 + 0.12 * local["gesture_energy"] + 0.06 * local["directional_stress"]) * flow_vec[1]
                + (0.18 + 0.06 * local["directional_stress"]) * tension_grad[1]
                + (0.18 + 0.12 * local["continuity"] + 0.08 * local["anchoring"]) * orient[1]
                + (0.06 + 0.14 * local["gesture_energy"] - 0.08 * local_form) * random_vec[1]
                + (0.04 + 0.10 * local_form) * center_vec[1]
            )

            heading = normalize((vx, vy))
            if heading == (0.0, 0.0):
                heading = (math.cos(base_angle), math.sin(base_angle))

            local_step = step_mm * (
                0.94
                + 0.10 * local["scale"]
                + 0.08 * local["gesture_energy"]
                - 0.08 * local_form
                + 0.04 * local["openness"]
            )
            nxt = self._bounded_step(current, heading, local_step)
            if math.hypot(nxt[0] - current[0], nxt[1] - current[1]) < 0.2:
                break
            points.append(nxt)

        return points
