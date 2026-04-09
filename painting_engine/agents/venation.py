from __future__ import annotations

import math

from ..config import EngineConfig, Faction
from ..geometry import normalize, rotate
from ..randomness import RandomLike
from ..state import CanvasState
from ..types import Point, Stroke
from .base import BaseAgent


class VenationAgent(BaseAgent):
    """Space-colonization-inspired growth of branching venation lines."""

    def __init__(self, name: str, faction: Faction, config: EngineConfig) -> None:
        super().__init__(name=name, faction=faction, config=config)
        self._canvas_key: tuple[int, int] | None = None
        self._tips: list[Point] = []
        self._tip_dirs: list[Point] = []
        self._tip_vigor: list[float] = []
        self._tip_age: list[int] = []
        self._auxins: list[Point] = []
        self._root_anchors: list[Point] = []
        self._last_tip_idx: int | None = None

    def phase_weight(self, phase: str, turn: int, total_turns: int) -> float:
        weights = {
            "seed": 1.00,
            "grow": 1.00,
            "disrupt": 0.32,
            "resolve": 0.72,
        }
        return weights.get(phase, 0.9)

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        self._ensure_initialized(state, rng)
        proposals: list[Stroke] = []

        for _ in range(max(1, count)):
            stroke = self._grow_one(state, rng)
            if stroke is not None:
                proposals.append(stroke)

        return proposals

    def _ensure_initialized(self, state: CanvasState, rng: RandomLike) -> None:
        key = (int(state.width_mm), int(state.height_mm))
        if self._canvas_key == key and self._tips and self._auxins:
            return

        self._canvas_key = key
        self._tips = []
        self._tip_dirs = []
        self._tip_vigor = []
        self._tip_age = []
        self._auxins = []
        self._root_anchors = []
        self._last_tip_idx = None

        cx = state.width_mm * 0.5
        cy = state.height_mm * 0.5
        continuation_bias = 1.0 if state.turn > 1 else 0.0
        controls = self._control_profile(state, (cx, cy))
        n_roots = max(
            2,
            min(
                9,
                int(
                    round(
                        (6 + 1.6 * controls["branching"] - 1.2 * controls["openness"])
                        * (1.0 - 0.40 * continuation_bias)
                    )
                ),
            ),
        )
        shape_emphasis = max(
            0.0,
            min(
                1.0,
                0.36 * controls["continuity"]
                + 0.28 * controls["anchoring"]
                + 0.22 * controls["openness"]
                - 0.18 * controls["directional_stress"],
            ),
        )

        for idx in range(n_roots):
            angle = (idx / n_roots) * math.tau + rng.uniform(-0.15, 0.15) * (1.0 - 0.35 * shape_emphasis)
            radius = rng.uniform(45.0, 140.0) * (
                1.0 - 0.20 * shape_emphasis + 0.10 * controls["openness"] - 0.42 * continuation_bias
            )
            ring_point = (cx + radius * math.cos(angle), cy + radius * math.sin(angle))
            seed = state.choose_seed_point(rng, faction="order", candidates=64, agent_name=self.name)
            root_pull = max(
                0.18,
                min(
                    0.76,
                    0.44 + 0.24 * controls["anchoring"] + 0.10 * shape_emphasis - 0.18 * continuation_bias,
                ),
            )
            root = state.clamp_point(
                (
                    seed[0] * (1.0 - root_pull) + ring_point[0] * root_pull,
                    seed[1] * (1.0 - root_pull) + ring_point[1] * root_pull,
                )
            )
            direction = normalize((root[0] - cx, root[1] - cy))
            if direction == (0.0, 0.0):
                direction = (math.cos(angle), math.sin(angle))
            if continuation_bias > 0.0:
                orient = normalize(state.sample_orientation(root))
                if orient != (0.0, 0.0):
                    direction = normalize(
                        (
                            direction[0] * (1.0 - 0.55 * continuation_bias) + orient[0] * (0.55 * continuation_bias),
                            direction[1] * (1.0 - 0.55 * continuation_bias) + orient[1] * (0.55 * continuation_bias),
                        )
                    )
            step = rng.uniform(10.0, 28.0) * (
                1.0 + 0.14 * controls["scale"] + 0.12 * shape_emphasis - 0.24 * continuation_bias
            )
            tip = state.clamp_point((root[0] + direction[0] * step, root[1] + direction[1] * step))
            self._root_anchors.append(root)
            self._tips.append(tip)
            self._tip_dirs.append(direction)
            self._tip_vigor.append(0.68 + 0.12 * shape_emphasis)
            self._tip_age.append(0)

        area = state.width_mm * state.height_mm
        auxin_count = int(area / (170.0 * 170.0))
        auxin_count = max(120, min(1600, int(round(auxin_count * (1.0 - 0.28 * continuation_bias)))))
        margin = max(30.0, self.config.brush_width_mm * 10.0)
        for i in range(auxin_count):
            if self._root_anchors and (i % 2 == 0 or continuation_bias > 0.0):
                root = self._root_anchors[i % len(self._root_anchors)]
                spread = rng.uniform(60.0, 220.0) * (
                    1.0 + 0.18 * controls["openness"] - 0.26 * continuation_bias
                )
                ang = rng.uniform(0.0, math.tau)
                point = state.clamp_point((root[0] + math.cos(ang) * spread, root[1] + math.sin(ang) * spread))
            else:
                point = (
                    rng.uniform(margin, max(margin + 1.0, state.width_mm - margin)),
                    rng.uniform(margin, max(margin + 1.0, state.height_mm - margin)),
                )
            self._auxins.append(point)

    def _grow_one(self, state: CanvasState, rng: RandomLike) -> Stroke | None:
        if not self._tips:
            return None

        if len(self._auxins) < 40:
            self._reseed_auxins(state, rng, count=140)

        if self._last_tip_idx is not None and 0 <= self._last_tip_idx < len(self._tips) and rng.random() < 0.64:
            idx = self._last_tip_idx
        else:
            idx = rng.randint(0, len(self._tips) - 1)
        tip = self._tips[idx]
        tip_dir = self._tip_dirs[idx]
        tip_vigor = self._tip_vigor[idx]
        tip_age = self._tip_age[idx]
        continuation_bias = 1.0 if state.turn > 1 else 0.0
        controls = self._control_profile(state, tip)
        anchoring = controls["anchoring"]
        branching = controls["branching"]
        continuity = controls["continuity"]
        directional_stress = controls["directional_stress"]
        scale = controls["scale"]
        openness = controls["openness"]
        shape_emphasis = max(
            0.0,
            min(
                1.0,
                0.34 * continuity
                + 0.26 * anchoring
                + 0.22 * openness
                - 0.18 * directional_stress,
            ),
        )

        attraction_radius = rng.uniform(120.0, 240.0) * (
            1.0 + 0.12 * branching + 0.08 * scale - 0.18 * continuation_bias
        )
        kill_radius = rng.uniform(22.0, 44.0) * (
            1.0 + 0.06 * anchoring - 0.10 * openness - 0.10 * continuation_bias
        )

        accum = (0.0, 0.0)
        supporters = 0
        remaining: list[Point] = []

        for aux in self._auxins:
            dx = aux[0] - tip[0]
            dy = aux[1] - tip[1]
            dist = math.hypot(dx, dy)
            if dist < kill_radius:
                continue
            if dist < attraction_radius and dist > 1e-6:
                inv = 1.0 / dist
                accum = (accum[0] + dx * inv, accum[1] + dy * inv)
                supporters += 1
            remaining.append(aux)

        self._auxins = remaining
        support_norm = max(0.0, min(1.0, supporters / 9.0))
        next_vigor = max(
            0.0,
            min(
                1.0,
                0.62 * tip_vigor
                + 0.28 * support_norm
                + 0.08 * continuity
                + 0.06 * anchoring
                - 0.05 * openness,
            ),
        )

        if supporters > 0:
            target = normalize(accum)
            tip_mix = max(0.50, min(0.88, 0.65 + 0.16 * continuity + 0.10 * anchoring + 0.08 * shape_emphasis))
            target_mix = max(0.16, min(0.54, 1.0 - tip_mix))
            heading = normalize(
                (
                    tip_mix * tip_dir[0] + target_mix * target[0],
                    tip_mix * tip_dir[1] + target_mix * target[1],
                )
            )
            if heading == (0.0, 0.0):
                heading = target
        else:
            jitter = rng.uniform(-0.45, 0.45) * (
                1.0 + 0.28 * directional_stress - 0.24 * continuity - 0.16 * shape_emphasis
            )
            heading = normalize(rotate(tip_dir, jitter))

        if heading == (0.0, 0.0):
            angle = rng.uniform(0.0, math.tau)
            heading = (math.cos(angle), math.sin(angle))

        segment_len = rng.uniform(16.0, 42.0) * (
            1.0
            + 0.18 * scale
            + 0.08 * anchoring
            + 0.08 * shape_emphasis
            - 0.24 * continuation_bias
        )
        p0 = tip
        closure_bias = max(
            0.0,
            min(
                1.0,
                0.26
                + 0.22 * continuity
                + 0.16 * anchoring
                - 0.22 * openness
                + 0.08 * tip_vigor
                + 0.18 * continuation_bias,
            ),
        )
        closure_idx, closure_dist = self._nearest_tip(idx, p0)
        p1 = self._bounded_step(p0, heading, segment_len)
        closed_loop = False
        if (
            closure_idx is not None
            and supporters <= 1
            and closure_dist <= max(28.0, segment_len * (1.5 + 0.7 * closure_bias))
            and rng.random() < closure_bias
        ):
            other_tip = self._tips[closure_idx]
            toward_other = normalize((other_tip[0] - p0[0], other_tip[1] - p0[1]))
            if toward_other != (0.0, 0.0):
                heading = toward_other
                p1 = other_tip
                closed_loop = True

        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 0.2:
            return None

        bend_dir = rotate(heading, math.pi * 0.5)
        bend_sigma = segment_len * max(0.06, 0.18 + 0.08 * directional_stress - 0.08 * continuity - 0.08 * shape_emphasis)
        bend_mag = rng.gauss(0.0, bend_sigma)
        mid = state.clamp_point(
            (
                0.5 * (p0[0] + p1[0]) + bend_dir[0] * bend_mag,
                0.5 * (p0[1] + p1[1]) + bend_dir[1] * bend_mag,
            )
        )

        self._tips[idx] = p1
        self._tip_dirs[idx] = heading
        self._tip_vigor[idx] = next_vigor
        self._tip_age[idx] = tip_age + 1
        self._last_tip_idx = idx

        branch_prob = (
            0.22
            + 0.18 * branching
            + 0.08 * anchoring
            - 0.06 * openness
            - 0.08 * shape_emphasis
            - 0.18 * continuation_bias
        )
        branch_prob = max(0.02, min(0.48, branch_prob))
        should_branch = supporters >= (2 + int(round(continuation_bias))) and len(self._tips) < 260 and rng.random() < branch_prob
        if should_branch:
            branch_dir = normalize(rotate(heading, rng.uniform(-1.15, 1.15)))
            if branch_dir != (0.0, 0.0):
                self._tips.append(p1)
                self._tip_dirs.append(branch_dir)
                self._tip_vigor.append(max(0.18, next_vigor * rng.uniform(0.58, 0.82)))
                self._tip_age.append(0)

        prune_prob = max(
            0.0,
            min(
                0.42,
                0.03
                + 0.10 * openness
                + 0.12 * max(0.0, 0.32 - next_vigor)
                + 0.05 * (tip_age / 10.0)
                + 0.06 * continuation_bias,
            ),
        )
        if (
            supporters == 0
            and not closed_loop
            and len(self._tips) > 12
            and tip_age >= 3
            and rng.random() < prune_prob
        ):
            self._drop_tip(idx)
            return None

        if closed_loop:
            self._tip_vigor[idx] = min(1.0, self._tip_vigor[idx] + 0.16)
            if len(self._tips) > 10 and rng.random() < 0.35:
                self._drop_tip(idx)

        return Stroke(
            points=[p0, mid, p1],
            width_mm=self._stroke_width(
                rng,
                0.70 + 0.06 * anchoring + 0.06 * support_norm,
                1.38 + 0.16 * scale + 0.18 * next_vigor + 0.10 * support_norm - 0.12 * continuation_bias,
            ),
            intensity=self._stroke_intensity(
                rng,
                0.64 + 0.06 * next_vigor,
                1.08 + 0.12 * branching + 0.10 * support_norm - 0.10 * continuation_bias,
            ),
            agent_name=self.name,
            faction=self.faction,
        )

    def _reseed_auxins(self, state: CanvasState, rng: RandomLike, count: int) -> None:
        margin = max(24.0, self.config.brush_width_mm * 8.0)
        for i in range(count):
            if self._tips and i % 2 == 0:
                tip = self._tips[i % len(self._tips)]
                spread = rng.uniform(48.0, 180.0)
                angle = rng.uniform(0.0, math.tau)
                point = state.clamp_point((tip[0] + math.cos(angle) * spread, tip[1] + math.sin(angle) * spread))
            elif self._root_anchors and i % 3 == 0:
                root = self._root_anchors[i % len(self._root_anchors)]
                spread = rng.uniform(70.0, 220.0)
                angle = rng.uniform(0.0, math.tau)
                point = state.clamp_point((root[0] + math.cos(angle) * spread, root[1] + math.sin(angle) * spread))
            else:
                point = (
                    rng.uniform(margin, max(margin + 1.0, state.width_mm - margin)),
                    rng.uniform(margin, max(margin + 1.0, state.height_mm - margin)),
                )
            self._auxins.append(point)

    def _nearest_tip(self, idx: int, point: Point) -> tuple[int | None, float]:
        best_idx: int | None = None
        best_dist = 1e9
        for other_idx, other_tip in enumerate(self._tips):
            if other_idx == idx:
                continue
            dist = math.hypot(other_tip[0] - point[0], other_tip[1] - point[1])
            if dist < best_dist:
                best_idx = other_idx
                best_dist = dist
        return best_idx, best_dist

    def _drop_tip(self, idx: int) -> None:
        if not (0 <= idx < len(self._tips)):
            return
        self._tips.pop(idx)
        self._tip_dirs.pop(idx)
        self._tip_vigor.pop(idx)
        self._tip_age.pop(idx)
        if self._last_tip_idx is not None:
            if self._last_tip_idx == idx:
                self._last_tip_idx = None
            elif self._last_tip_idx > idx:
                self._last_tip_idx -= 1
