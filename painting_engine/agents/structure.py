from __future__ import annotations

import math

from ..geometry import normalize
from ..randomness import RandomLike
from ..state import CanvasState
from ..types import Point, Stroke
from .base import BaseAgent


class StructureAgent(BaseAgent):
    """Order faction: smooth growth-like strokes that consolidate and extend structure."""

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        proposals: list[Stroke] = []

        for _ in range(count):
            start = state.choose_seed_point(rng, faction="order", agent_name=self.name)
            controls = self._control_profile(state, start)
            points = self._trace_structure_path(start, state, rng, controls=controls)
            if len(points) < 3:
                continue
            proposals.append(
                Stroke(
                    points=points,
                    width_mm=self._stroke_width(
                        rng,
                        0.76 + 0.06 * controls["continuity"],
                        1.22 + 0.10 * controls["scale"] + 0.06 * controls["anchoring"],
                    ),
                    intensity=self._stroke_intensity(
                        rng,
                        0.70,
                        1.08 + 0.08 * controls["continuity"] + 0.06 * controls["anchoring"],
                    ),
                    agent_name=self.name,
                    faction=self.faction,
                )
            )

        return proposals

    def _trace_structure_path(
        self,
        start: Point,
        state: CanvasState,
        rng: RandomLike,
        *,
        controls: dict[str, float],
    ) -> list[Point]:
        points: list[Point] = [start]
        structural_discipline = max(
            0.0,
            min(
                1.0,
                0.40 * controls["continuity"]
                + 0.28 * controls["anchoring"]
                + 0.18 * controls["openness"]
                - 0.16 * controls["directional_stress"]
                - 0.12 * controls["gesture_energy"]
                - 0.10 * controls["overlap"],
            ),
        )
        n_steps = max(
            8,
            int(
                round(
                    self._point_count(rng)
                    * (
                        0.92
                        + 0.18 * controls["continuity"]
                        + 0.10 * controls["scale"]
                        + 0.06 * controls["openness"]
                    )
                )
            ),
        )
        step_mm = self._random_step(rng) * (
            0.78
            + 0.10 * controls["scale"]
            + 0.08 * controls["openness"]
            - 0.06 * controls["overlap"]
        )

        orient = normalize(state.sample_orientation(start))
        if orient == (0.0, 0.0):
            angle = rng.uniform(0.0, math.tau)
            heading = (math.cos(angle), math.sin(angle))
        else:
            heading = orient

        center = (state.width_mm * 0.5, state.height_mm * 0.5)

        for _ in range(n_steps):
            current = points[-1]
            local = self._control_profile(state, current)
            tension_grad = normalize(state.sample_gradient(state.tension, current))
            local_orient = normalize(state.sample_orientation(current))
            center_pull = normalize((center[0] - current[0], center[1] - current[1]))
            inward_bias = max(
                0.0,
                min(
                    1.0,
                    0.36 * local["continuity"]
                    + 0.26 * local["anchoring"]
                    + 0.18 * local["openness"]
                    - 0.16 * local["gesture_energy"]
                    - 0.12 * local["directional_stress"],
                ),
            )

            if local_orient == (0.0, 0.0):
                local_orient = heading

            noise = normalize((rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)))
            blend_x = (
                (0.36 + 0.10 * local["continuity"]) * heading[0]
                + (0.24 + 0.10 * local["continuity"] + 0.06 * local["anchoring"]) * local_orient[0]
                + (0.18 + 0.06 * local["openness"] - 0.05 * local["overlap"]) * tension_grad[0]
                + (0.06 + 0.16 * inward_bias) * center_pull[0]
                + (0.06 + 0.05 * local["directional_stress"] - 0.08 * inward_bias) * noise[0]
            )
            blend_y = (
                (0.36 + 0.10 * local["continuity"]) * heading[1]
                + (0.24 + 0.10 * local["continuity"] + 0.06 * local["anchoring"]) * local_orient[1]
                + (0.18 + 0.06 * local["openness"] - 0.05 * local["overlap"]) * tension_grad[1]
                + (0.06 + 0.16 * inward_bias) * center_pull[1]
                + (0.06 + 0.05 * local["directional_stress"] - 0.08 * inward_bias) * noise[1]
            )

            heading = normalize((blend_x, blend_y))
            if heading == (0.0, 0.0):
                angle = rng.uniform(0.0, math.tau)
                heading = (math.cos(angle), math.sin(angle))

            jitter_sigma = max(
                0.02,
                0.08
                + 0.12 * local["gesture_energy"]
                + 0.08 * local["directional_stress"]
                - 0.08 * local["continuity"]
                - 0.06 * local["anchoring"]
                - 0.05 * structural_discipline,
            )
            jitter = rng.gauss(0.0, jitter_sigma)
            c = math.cos(jitter)
            s = math.sin(jitter)
            heading = normalize((heading[0] * c - heading[1] * s, heading[0] * s + heading[1] * c))

            local_step = step_mm * (
                0.92
                + 0.10 * local["scale"]
                + 0.06 * local["openness"]
                - 0.06 * local["overlap"]
                + 0.04 * local["continuity"]
            )
            nxt = self._bounded_step(current, heading, local_step)
            if math.hypot(nxt[0] - current[0], nxt[1] - current[1]) < 0.2:
                break
            points.append(nxt)

        return points
