from __future__ import annotations

import math
from dataclasses import dataclass

from ..config import EngineConfig, Faction
from ..geometry import normalize, rotate
from ..randomness import RandomLike
from ..state import CanvasState
from ..types import Point, Stroke
from .base import BaseAgent

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


@dataclass
class MotifAnchor:
    center: Point
    base_angle: float
    next_index: int
    radial_scale: float
    sign: float
    zone_role: str
    age: int
    radius_limit: float


class PhyllotaxisAnchorAgent(BaseAgent):
    """Golden-angle motif anchors for balance, counterweight, and shape scaffolding."""

    def __init__(self, name: str, faction: Faction, config: EngineConfig) -> None:
        super().__init__(name=name, faction=faction, config=config)
        self._canvas_key: tuple[int, int] | None = None
        self._anchors: list[MotifAnchor] = []

    def phase_weight(self, phase: str, turn: int, total_turns: int) -> float:
        weights = {
            "seed": 1.22,
            "grow": 1.02,
            "disrupt": 0.28,
            "resolve": 0.92,
        }
        return weights.get(phase, 0.88)

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        self._ensure_initialized(state, rng)
        proposals: list[Stroke] = []
        for _ in range(max(1, count)):
            anchor = self._choose_anchor(state, rng)
            if anchor is None:
                anchor = self._spawn_anchor(state, rng)
                if anchor is None:
                    continue
                self._anchors.append(anchor)
            stroke = self._emit_stroke(anchor, state, rng)
            if stroke is None:
                continue
            proposals.append(stroke)
            self._advance_anchor(anchor, state, rng)
        return proposals

    def _ensure_initialized(self, state: CanvasState, rng: RandomLike) -> None:
        key = (int(state.width_mm), int(state.height_mm))
        if self._canvas_key == key and self._anchors:
            return

        self._canvas_key = key
        self._anchors = []
        area = state.width_mm * state.height_mm
        anchor_count = max(3, min(10, int(round(area / (1100.0 * 1100.0))) + 2))
        for _ in range(anchor_count):
            anchor = self._spawn_anchor(state, rng)
            if anchor is not None:
                self._anchors.append(anchor)

    def _spawn_anchor(self, state: CanvasState, rng: RandomLike) -> MotifAnchor | None:
        center = state.choose_seed_point(rng, faction="order", candidates=72, agent_name=self.name)
        controls = self._control_profile(state, center)
        zone_role = state.sample_zone_role(center)
        radial_scale = self.config.brush_width_mm * rng.uniform(
            4.6 + 0.6 * controls["anchoring"],
            9.6 + 1.4 * controls["scale"] + 1.2 * controls["openness"],
        )
        radius_limit = min(state.width_mm, state.height_mm) * (
            0.11
            + 0.06 * controls["scale"]
            + 0.04 * controls["openness"]
            + (0.03 if zone_role in {"anchor", "counterweight"} else 0.0)
        )
        return MotifAnchor(
            center=center,
            base_angle=rng.uniform(0.0, math.tau),
            next_index=rng.randint(1, 10),
            radial_scale=radial_scale,
            sign=-1.0 if rng.random() < 0.5 else 1.0,
            zone_role=zone_role,
            age=0,
            radius_limit=max(80.0, radius_limit),
        )

    def _choose_anchor(self, state: CanvasState, rng: RandomLike) -> MotifAnchor | None:
        if not self._anchors:
            return None
        best: MotifAnchor | None = None
        best_score = -1e9
        sample_count = min(len(self._anchors), 24)
        for _ in range(sample_count):
            anchor = self._anchors[rng.randint(0, len(self._anchors) - 1)]
            controls = self._control_profile(state, anchor.center)
            zone_bias = state.sample_zone_module_bias(anchor.center, self.name)
            coverage = state.sample_coverage(anchor.center)
            tension = state.sample_tension(anchor.center)

            role_bonus = 0.0
            if anchor.zone_role == "anchor":
                role_bonus = 0.14
            elif anchor.zone_role == "counterweight":
                role_bonus = 0.12
            elif anchor.zone_role == "form":
                role_bonus = 0.08
            elif anchor.zone_role == "reserve":
                role_bonus = -0.16

            score = (
                0.36 * (1.0 - coverage)
                + 0.20 * tension
                + 0.20 * controls["anchoring"]
                + 0.12 * controls["continuity"]
                + 0.18 * (zone_bias - 1.0)
                + role_bonus
                - 0.02 * anchor.age
            )
            if score > best_score:
                best_score = score
                best = anchor
        return best

    def _emit_stroke(self, anchor: MotifAnchor, state: CanvasState, rng: RandomLike) -> Stroke | None:
        controls = self._control_profile(state, anchor.center)
        continuity = controls["continuity"]
        openness = controls["openness"]
        anchoring = controls["anchoring"]
        scale = controls["scale"]
        gesture_energy = controls["gesture_energy"]
        directional_stress = controls["directional_stress"]
        overlap = controls["overlap"]

        point_count = max(
            6,
            min(
                16,
                int(round(7 + 4.0 * continuity + 3.0 * scale + 2.0 * gesture_energy + 1.0 * anchoring)),
            ),
        )
        index_step = max(
            1,
            min(4, int(round(1.0 + 1.6 * openness + 0.8 * scale - 0.8 * max(0.0, overlap)))),
        )
        orient = normalize(state.sample_orientation(anchor.center))
        orient_blend = 0.20 + 0.18 * continuity if orient != (0.0, 0.0) else 0.0

        # Each stroke traces a short phyllotactic petal segment rather than a full spiral,
        # so repeated commits from the same anchor build rosette-like motifs over time.
        petal_amp = anchor.radial_scale * (
            0.42
            + 0.18 * gesture_energy
            + 0.12 * directional_stress
            + 0.12 * continuity
            - 0.10 * openness
        )
        anis_x = 1.0 + 0.22 * directional_stress
        anis_y = 1.0 - 0.16 * anchoring

        points: list[Point] = []
        for step_idx in range(point_count):
            spiral_idx = anchor.next_index + step_idx * index_step
            theta = anchor.base_angle + anchor.sign * spiral_idx * GOLDEN_ANGLE
            radius = anchor.radial_scale * math.sqrt(spiral_idx + 1.5) * (
                1.0 + 0.16 * scale + 0.10 * openness - 0.08 * anchoring
            )
            radial = (math.cos(theta), math.sin(theta))
            tangent = rotate(radial, anchor.sign * math.pi * 0.5)
            if orient_blend > 0.0:
                tangent = normalize(
                    (
                        tangent[0] * (1.0 - orient_blend) + orient[0] * orient_blend,
                        tangent[1] * (1.0 - orient_blend) + orient[1] * orient_blend,
                    )
                )
            envelope = math.sin((step_idx / max(1, point_count - 1)) * math.pi)
            tangential = petal_amp * envelope
            point = state.clamp_point(
                (
                    anchor.center[0] + radial[0] * radius * anis_x + tangent[0] * tangential,
                    anchor.center[1] + radial[1] * radius * anis_y + tangent[1] * tangential,
                )
            )
            if not points or math.hypot(point[0] - points[-1][0], point[1] - points[-1][1]) >= self.config.brush_width_mm * 0.3:
                points.append(point)

        if len(points) < 3:
            return None

        return Stroke(
            points=points,
            width_mm=self._stroke_width(
                rng,
                0.52 + 0.10 * anchoring + 0.06 * continuity,
                1.12 + 0.12 * scale + 0.08 * openness,
            ),
            intensity=self._stroke_intensity(
                rng,
                0.56,
                1.08 + 0.10 * continuity + 0.10 * anchoring + 0.08 * gesture_energy,
            ),
            agent_name=self.name,
            faction=self.faction,
        )

    def _advance_anchor(self, anchor: MotifAnchor, state: CanvasState, rng: RandomLike) -> None:
        controls = self._control_profile(state, anchor.center)
        index_jump = max(
            2,
            min(8, int(round(2.0 + 2.0 * controls["openness"] + 1.2 * controls["scale"] - 0.8 * controls["density"]))),
        )
        anchor.next_index += index_jump
        anchor.age += 1
        current_radius = anchor.radial_scale * math.sqrt(anchor.next_index + 1.5)
        if current_radius > anchor.radius_limit or anchor.age > 14:
            replacement = self._spawn_anchor(state, rng)
            if replacement is not None:
                anchor.center = replacement.center
                anchor.base_angle = replacement.base_angle
                anchor.next_index = replacement.next_index
                anchor.radial_scale = replacement.radial_scale
                anchor.sign = replacement.sign
                anchor.zone_role = replacement.zone_role
                anchor.age = replacement.age
                anchor.radius_limit = replacement.radius_limit
