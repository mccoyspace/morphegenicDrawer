from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import EngineConfig, Faction
from .geometry import clamp, normalize, resample_polyline
from .randomness import RandomLike
from .types import Point, Stroke
from .zoning import TerritoryZone, build_territories


@dataclass
class StrokeFeatures:
    coverage_mean: float
    tension_mean: float
    age_mean: float
    alignment_mean: float
    dominance_mean: float
    length_norm: float


class CanvasState:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.width_mm = float(config.width_mm)
        self.height_mm = float(config.height_mm)
        self.width_px = int(round(config.width_mm * config.px_per_mm))
        self.height_px = int(round(config.height_mm * config.px_per_mm))
        self.px_per_mm = config.px_per_mm
        self.turn = 0

        shape = (self.height_px, self.width_px)
        self.coverage = np.zeros(shape, dtype=np.float32)
        self.touched_turn = np.zeros(shape, dtype=np.int32)
        self.dir_x = np.zeros(shape, dtype=np.float32)
        self.dir_y = np.zeros(shape, dtype=np.float32)

        self.tension = np.ones(shape, dtype=np.float32)
        self.age_norm = np.ones(shape, dtype=np.float32)

        self.influence_cell_mm = float(max(20, config.influence_cell_mm))
        board_w = int(math.ceil(self.width_mm / self.influence_cell_mm))
        board_h = int(math.ceil(self.height_mm / self.influence_cell_mm))
        self.order_influence = np.zeros((board_h, board_w), dtype=np.float32)
        self.chaos_influence = np.zeros((board_h, board_w), dtype=np.float32)
        self.guidance_density = np.zeros((board_h, board_w), dtype=np.float32)
        self.guidance_order = np.zeros((board_h, board_w), dtype=np.float32)
        self.guidance_energy = np.zeros((board_h, board_w), dtype=np.float32)
        self.global_controls: dict[str, float] = {
            "density": 0.0,
            "openness": 0.0,
            "anchoring": 0.0,
            "branching": 0.0,
            "continuity": 0.0,
            "overlap": 0.0,
            "directional_stress": 0.0,
            "scale": 0.0,
            "gesture_energy": 0.0,
        }
        self.zone_blend = max(0.0, min(1.0, float(getattr(config, "zone_blend", 0.0) or 0.0)))
        self.zone_assignments = np.full((board_h, board_w), -1, dtype=np.int32)
        self.territories: list[TerritoryZone] = []
        self._territory_by_id: dict[str, TerritoryZone] = {}
        zone_count = max(0, int(getattr(config, "zone_count", 0) or 0))
        zone_relax_iterations = max(0, int(getattr(config, "zone_relax_iterations", 0) or 0))
        if zone_count > 0:
            territories, assignment = build_territories(
                width_mm=self.width_mm,
                height_mm=self.height_mm,
                cell_mm=self.influence_cell_mm,
                board_w=board_w,
                board_h=board_h,
                count=zone_count,
                relax_iterations=zone_relax_iterations,
                seed=int(config.seed),
            )
            self.territories = territories
            self.zone_assignments = assignment
            self._territory_by_id = {territory.zone_id: territory for territory in territories}

        self.strokes: list[Stroke] = []

    def _to_pixel(self, point_mm: Point) -> tuple[int, int]:
        x = int(round(point_mm[0] * self.px_per_mm))
        y = int(round(point_mm[1] * self.px_per_mm))
        x = max(0, min(self.width_px - 1, x))
        y = max(0, min(self.height_px - 1, y))
        return x, y

    def _to_board(self, point_mm: Point) -> tuple[int, int]:
        x = int(point_mm[0] / self.influence_cell_mm)
        y = int(point_mm[1] / self.influence_cell_mm)
        x = max(0, min(self.order_influence.shape[1] - 1, x))
        y = max(0, min(self.order_influence.shape[0] - 1, y))
        return x, y

    def clamp_point(self, point: Point) -> Point:
        return (
            clamp(point[0], 0.0, self.width_mm - 1.0 / self.px_per_mm),
            clamp(point[1], 0.0, self.height_mm - 1.0 / self.px_per_mm),
        )

    def refresh_analysis_maps(self) -> None:
        turn_denom = max(1, self.turn)
        age = np.clip(self.turn - self.touched_turn, 0, turn_denom).astype(np.float32)
        self.age_norm = age / float(turn_denom)

        c = self.coverage
        blur = (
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

        contrast = np.abs(c - blur)
        uncovered = 1.0 - c
        self.tension = np.clip(0.46 * uncovered + 0.34 * self.age_norm + 0.20 * contrast, 0.0, 1.0)

    def sample_scalar(self, field: np.ndarray, point_mm: Point) -> float:
        px, py = self._to_pixel(point_mm)
        return float(field[py, px])

    def sample_coverage(self, point_mm: Point) -> float:
        return self.sample_scalar(self.coverage, point_mm)

    def sample_tension(self, point_mm: Point) -> float:
        return self.sample_scalar(self.tension, point_mm)

    def sample_orientation(self, point_mm: Point) -> Point:
        px, py = self._to_pixel(point_mm)
        return (float(self.dir_x[py, px]), float(self.dir_y[py, px]))

    def sample_gradient(self, field: np.ndarray, point_mm: Point) -> Point:
        px, py = self._to_pixel(point_mm)
        x0 = max(0, px - 1)
        x1 = min(self.width_px - 1, px + 1)
        y0 = max(0, py - 1)
        y1 = min(self.height_px - 1, py + 1)
        gx = float(field[py, x1] - field[py, x0])
        gy = float(field[y1, px] - field[y0, px])
        return (gx, gy)

    def sample_dominance(self, point_mm: Point) -> float:
        bx, by = self._to_board(point_mm)
        raw = float(self.order_influence[by, bx] - self.chaos_influence[by, bx])
        return math.tanh(raw / 5.0)

    def sample_guidance(self, point_mm: Point) -> tuple[float, float, float]:
        bx, by = self._to_board(point_mm)
        return (
            float(self.guidance_density[by, bx]),
            float(self.guidance_order[by, bx]),
            float(self.guidance_energy[by, bx]),
        )

    def has_territories(self) -> bool:
        return bool(self.territories)

    def territory_summary(self) -> list[dict[str, object]]:
        return [territory.as_dict() for territory in self.territories]

    def _territory_index(self, point_mm: Point) -> int | None:
        if not self.territories:
            return None
        bx, by = self._to_board(point_mm)
        idx = int(self.zone_assignments[by, bx])
        if idx < 0 or idx >= len(self.territories):
            return None
        return idx

    def sample_territory(self, point_mm: Point) -> TerritoryZone | None:
        idx = self._territory_index(point_mm)
        if idx is None:
            return None
        return self.territories[idx]

    def sample_zone_module_bias(self, point_mm: Point, agent_name: str | None) -> float:
        if not agent_name:
            return 1.0
        territory = self.sample_territory(point_mm)
        if territory is None:
            return 1.0
        return float(territory.module_weight_overrides.get(agent_name, 1.0))

    def sample_zone_permeability(self, point_mm: Point) -> float:
        territory = self.sample_territory(point_mm)
        if territory is None:
            return 0.5
        return float(territory.permeability)

    def sample_zone_role(self, point_mm: Point) -> str:
        territory = self.sample_territory(point_mm)
        if territory is None:
            return ""
        return str(territory.role)

    def sample_zone_boundary_proximity(self, point_mm: Point) -> float:
        idx = self._territory_index(point_mm)
        if idx is None:
            return 0.0
        bx, by = self._to_board(point_mm)
        for radius, strength in ((1, 1.0), (2, 0.55), (3, 0.25)):
            y0 = max(0, by - radius)
            y1 = min(self.zone_assignments.shape[0] - 1, by + radius)
            x0 = max(0, bx - radius)
            x1 = min(self.zone_assignments.shape[1] - 1, bx + radius)
            local = self.zone_assignments[y0 : y1 + 1, x0 : x1 + 1]
            if np.any(local != idx):
                return strength
        return 0.0

    def territory_boxes_with_coverage(self) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for idx, territory in enumerate(self.territories):
            mask = self.zone_assignments == idx
            if not np.any(mask):
                coverage = 0.0
            else:
                samples: list[float] = []
                ys, xs = np.where(mask)
                for by, bx in zip(ys.tolist(), xs.tolist()):
                    point = self.clamp_point(
                        (
                            (float(bx) + 0.5) * self.influence_cell_mm,
                            (float(by) + 0.5) * self.influence_cell_mm,
                        )
                    )
                    samples.append(self.sample_coverage(point))
                coverage = float(np.mean(samples)) if samples else 0.0
            item = territory.as_dict()
            item["coverage"] = coverage
            out.append(item)
        return out

    def clear_guidance(self) -> None:
        self.guidance_density.fill(0.0)
        self.guidance_order.fill(0.0)
        self.guidance_energy.fill(0.0)

    def set_global_controls(self, controls: dict[str, object] | None) -> None:
        next_controls = {key: 0.0 for key in self.global_controls}
        if isinstance(controls, dict):
            for key in next_controls:
                try:
                    next_controls[key] = max(-1.0, min(1.0, float(controls.get(key, 0.0))))
                except (TypeError, ValueError):
                    next_controls[key] = 0.0
        self.global_controls = next_controls

    def sample_control_profile(self, point_mm: Point) -> dict[str, float]:
        density_local, order_local, energy_local = self.sample_guidance(point_mm)
        profile = dict(self.global_controls)

        profile["density"] = max(-1.0, min(1.0, profile["density"] + 0.70 * density_local))
        profile["openness"] = max(-1.0, min(1.0, profile["openness"] - 0.62 * density_local + 0.10 * order_local))
        profile["anchoring"] = max(-1.0, min(1.0, profile["anchoring"] + 0.78 * order_local))
        profile["branching"] = max(
            -1.0,
            min(1.0, profile["branching"] + 0.34 * order_local + 0.12 * energy_local + 0.10 * density_local),
        )
        profile["continuity"] = max(
            -1.0,
            min(1.0, profile["continuity"] + 0.48 * order_local - 0.10 * energy_local - 0.08 * density_local),
        )
        profile["overlap"] = max(
            -1.0,
            min(1.0, profile["overlap"] + 0.24 * density_local + 0.22 * energy_local - 0.12 * order_local),
        )
        profile["directional_stress"] = max(
            -1.0,
            min(1.0, profile["directional_stress"] + 0.68 * energy_local - 0.10 * order_local),
        )
        profile["scale"] = max(
            -1.0,
            min(1.0, profile["scale"] + 0.26 * energy_local + 0.16 * order_local + 0.08 * density_local),
        )
        profile["gesture_energy"] = max(
            -1.0,
            min(1.0, profile["gesture_energy"] + 0.78 * energy_local - 0.06 * order_local),
        )
        territory = self.sample_territory(point_mm)
        if territory is not None and self.zone_blend > 0.0:
            for key, value in territory.control_targets.items():
                if key not in profile:
                    continue
                profile[key] = max(
                    -1.0,
                    min(1.0, profile[key] + self.zone_blend * float(value)),
                )
            permeability = float(territory.permeability)
            boundary = self.sample_zone_boundary_proximity(point_mm)
            role = str(territory.role)
            if boundary > 0.0:
                if role in {"anchor", "form"}:
                    profile["continuity"] = max(-1.0, min(1.0, profile["continuity"] + boundary * 0.12))
                    profile["anchoring"] = max(-1.0, min(1.0, profile["anchoring"] + boundary * 0.10))
                    profile["overlap"] = max(-1.0, min(1.0, profile["overlap"] - boundary * 0.14))
                    profile["gesture_energy"] = max(-1.0, min(1.0, profile["gesture_energy"] - boundary * 0.05))
                elif role == "reserve":
                    profile["openness"] = max(-1.0, min(1.0, profile["openness"] + boundary * 0.16))
                    profile["density"] = max(-1.0, min(1.0, profile["density"] - boundary * 0.10))
                    profile["overlap"] = max(-1.0, min(1.0, profile["overlap"] - boundary * 0.16))
                    profile["gesture_energy"] = max(-1.0, min(1.0, profile["gesture_energy"] - boundary * 0.06))
                elif role in {"conduit", "field"} and permeability >= 0.58:
                    profile["continuity"] = max(-1.0, min(1.0, profile["continuity"] + boundary * 0.08))
                    profile["branching"] = max(-1.0, min(1.0, profile["branching"] + boundary * 0.09))
                    profile["overlap"] = max(-1.0, min(1.0, profile["overlap"] + boundary * 0.05))
                    profile["scale"] = max(-1.0, min(1.0, profile["scale"] + boundary * 0.05))
                elif role == "tension":
                    profile["directional_stress"] = max(
                        -1.0,
                        min(1.0, profile["directional_stress"] + boundary * 0.10),
                    )
                    profile["gesture_energy"] = max(-1.0, min(1.0, profile["gesture_energy"] + boundary * 0.08))
                    profile["scale"] = max(-1.0, min(1.0, profile["scale"] + boundary * 0.04))
        return profile

    def apply_regional_guidance(self, directives: list[dict[str, object]]) -> None:
        self.clear_guidance()
        if not directives:
            return

        for item in directives:
            try:
                x_mm = float(item.get("x_mm", 0.0))
                y_mm = float(item.get("y_mm", 0.0))
                w_mm = float(item.get("width_mm", self.influence_cell_mm * 2.0))
                h_mm = float(item.get("height_mm", self.influence_cell_mm * 2.0))
                strength = max(0.0, min(1.0, float(item.get("strength", 0.0))))
            except (TypeError, ValueError):
                continue

            bias = str(item.get("bias", "")).strip()
            if not bias or strength <= 0.0:
                continue
            zone_id = str(item.get("zone_id", "")).strip()
            if zone_id and zone_id in self._territory_by_id:
                territory = self._territory_by_id[zone_id]
                zone_idx = next((idx for idx, row in enumerate(self.territories) if row.zone_id == territory.zone_id), None)
                if zone_idx is None:
                    continue
                mask = self.zone_assignments == zone_idx
                if not np.any(mask):
                    continue
                xs = ys = None
            else:
                x0 = max(0.0, x_mm)
                y0 = max(0.0, y_mm)
                x1 = min(self.width_mm, x0 + max(self.influence_cell_mm, w_mm))
                y1 = min(self.height_mm, y0 + max(self.influence_cell_mm, h_mm))

                bx0, by0 = self._to_board((x0, y0))
                bx1, by1 = self._to_board((max(x0, x1 - 1.0), max(y0, y1 - 1.0)))
                xs = slice(min(bx0, bx1), max(bx0, bx1) + 1)
                ys = slice(min(by0, by1), max(by0, by1) + 1)
                mask = None

            if bias == "increase_density":
                if mask is None:
                    self.guidance_density[ys, xs] += strength
                else:
                    self.guidance_density[mask] += strength
            elif bias == "decrease_density":
                if mask is None:
                    self.guidance_density[ys, xs] -= strength
                else:
                    self.guidance_density[mask] -= strength
            elif bias == "open_space":
                if mask is None:
                    self.guidance_density[ys, xs] -= strength * 1.2
                    self.guidance_order[ys, xs] += strength * 0.2
                else:
                    self.guidance_density[mask] -= strength * 1.2
                    self.guidance_order[mask] += strength * 0.2
            elif bias == "stabilize":
                if mask is None:
                    self.guidance_order[ys, xs] += strength
                    self.guidance_energy[ys, xs] -= strength * 0.3
                else:
                    self.guidance_order[mask] += strength
                    self.guidance_energy[mask] -= strength * 0.3
            elif bias == "energize":
                if mask is None:
                    self.guidance_energy[ys, xs] += strength
                    self.guidance_order[ys, xs] -= strength * 0.15
                else:
                    self.guidance_energy[mask] += strength
                    self.guidance_order[mask] -= strength * 0.15
            elif bias == "anchor":
                if mask is None:
                    self.guidance_order[ys, xs] += strength * 1.2
                    self.guidance_density[ys, xs] += strength * 0.35
                else:
                    self.guidance_order[mask] += strength * 1.2
                    self.guidance_density[mask] += strength * 0.35

        np.clip(self.guidance_density, -1.5, 1.5, out=self.guidance_density)
        np.clip(self.guidance_order, -1.5, 1.5, out=self.guidance_order)
        np.clip(self.guidance_energy, -1.5, 1.5, out=self.guidance_energy)

    def choose_seed_point(
        self,
        rng: RandomLike,
        faction: Faction,
        candidates: int = 96,
        agent_name: str | None = None,
    ) -> Point:
        best: Point | None = None
        best_score = -1e9
        center = (self.width_mm * 0.5, self.height_mm * 0.5)
        max_center_dist = max(1.0, math.hypot(center[0], center[1]))

        for _ in range(candidates):
            point = (rng.uniform(0.0, self.width_mm), rng.uniform(0.0, self.height_mm))
            tension = self.sample_tension(point)
            coverage = self.sample_coverage(point)
            dominance = self.sample_dominance(point)
            controls = self.sample_control_profile(point)
            center_dist = math.hypot(point[0] - center[0], point[1] - center[1])
            center_pull = max(0.0, min(1.0, 1.0 - center_dist / max_center_dist))
            edge_margin = min(point[0], point[1], self.width_mm - point[0], self.height_mm - point[1])
            edge_clearance = max(0.0, min(1.0, edge_margin / max(1.0, min(self.width_mm, self.height_mm) * 0.5)))
            zone_bias = self.sample_zone_module_bias(point, agent_name)
            zone_boundary = self.sample_zone_boundary_proximity(point)
            zone_permeability = self.sample_zone_permeability(point)
            zone_role = self.sample_zone_role(point)
            orient = self.sample_orientation(point)
            orientation_support = max(0.0, min(1.0, math.hypot(orient[0], orient[1])))
            structure_bridge = max(0.0, 1.0 - abs(coverage - 0.12) / 0.16)
            low_coverage_penalty = max(0.0, min(1.0, (0.03 - coverage) / 0.03))
            center_lane = max(0.0, 1.0 - abs((point[0] / max(1.0, self.width_mm)) - 0.5) / 0.35)
            form_discipline = max(
                0.0,
                min(
                    1.0,
                    0.36 * controls["continuity"]
                    + 0.28 * controls["openness"]
                    + 0.22 * controls["anchoring"]
                    - 0.18 * controls["gesture_energy"]
                    - 0.16 * controls["directional_stress"]
                    - 0.14 * controls["overlap"],
                ),
            )
            zone_seed_bonus = 0.0
            if zone_boundary > 0.0:
                low_perm = max(0.0, min(1.0, (0.45 - zone_permeability) / 0.25))
                high_perm = max(0.0, min(1.0, (zone_permeability - 0.5) / 0.25))
                if agent_name in {"differential", "rd_contour"}:
                    if zone_role in {"form", "anchor"}:
                        zone_seed_bonus += zone_boundary * (0.08 * low_perm + 0.03)
                    elif zone_role == "conduit":
                        zone_seed_bonus += zone_boundary * (0.06 * high_perm + 0.02)
                    elif zone_role == "reserve":
                        zone_seed_bonus -= zone_boundary * 0.03
                elif agent_name == "eden":
                    if zone_role in {"form", "anchor", "counterweight"}:
                        zone_seed_bonus += zone_boundary * (0.11 * low_perm + 0.04)
                    elif zone_role == "conduit":
                        zone_seed_bonus += zone_boundary * 0.03
                    elif zone_role == "reserve":
                        zone_seed_bonus -= zone_boundary * (0.08 * low_perm + 0.03)
                elif agent_name == "dla":
                    if zone_role in {"conduit", "field", "tension"}:
                        zone_seed_bonus += zone_boundary * (0.10 * high_perm + 0.03)
                    elif zone_role == "counterweight":
                        zone_seed_bonus += zone_boundary * 0.02
                    elif zone_role in {"anchor", "reserve"}:
                        zone_seed_bonus -= zone_boundary * (0.10 * low_perm + 0.03)
                elif agent_name == "field_contour":
                    if zone_role in {"form", "anchor"}:
                        zone_seed_bonus += zone_boundary * (0.10 * low_perm + 0.04)
                    elif zone_role == "conduit":
                        zone_seed_bonus += zone_boundary * (0.07 * high_perm + 0.03)
                    elif zone_role == "reserve":
                        zone_seed_bonus -= zone_boundary * 0.02
                elif agent_name == "phyllotaxis":
                    if zone_role in {"anchor", "counterweight"}:
                        zone_seed_bonus += zone_boundary * (0.12 * low_perm + 0.04)
                    elif zone_role == "form":
                        zone_seed_bonus += zone_boundary * (0.07 * low_perm + 0.03)
                    elif zone_role == "reserve":
                        zone_seed_bonus -= zone_boundary * (0.09 * low_perm + 0.03)
                elif agent_name == "flow_advection":
                    if zone_role in {"conduit", "tension"}:
                        zone_seed_bonus += zone_boundary * (0.10 * high_perm + 0.05)
                    elif zone_role == "field":
                        zone_seed_bonus += zone_boundary * (0.08 * high_perm + 0.04)
                    elif zone_role == "form":
                        zone_seed_bonus += zone_boundary * (0.04 * low_perm + 0.02)
                    elif zone_role == "reserve":
                        zone_seed_bonus -= zone_boundary * (0.10 * low_perm + 0.04)
                elif agent_name == "transition_field":
                    if zone_role in {"form", "anchor"}:
                        zone_seed_bonus += zone_boundary * (0.11 * low_perm + 0.05)
                    elif zone_role in {"tension", "conduit"}:
                        zone_seed_bonus += zone_boundary * (0.08 * high_perm + 0.04)
                    elif zone_role == "field":
                        zone_seed_bonus += zone_boundary * (0.06 * high_perm + 0.03)
                    elif zone_role == "reserve":
                        zone_seed_bonus -= zone_boundary * (0.12 * low_perm + 0.05)
                elif agent_name == "venation":
                    if zone_role in {"anchor", "counterweight"}:
                        zone_seed_bonus += zone_boundary * (0.07 * low_perm + 0.03)
                    elif zone_role == "reserve":
                        zone_seed_bonus -= zone_boundary * 0.05
                elif agent_name == "physarum":
                    if zone_role in {"conduit", "field", "tension"}:
                        zone_seed_bonus += zone_boundary * (0.06 * high_perm + 0.02)
                    elif zone_role in {"reserve", "anchor"}:
                        zone_seed_bonus -= zone_boundary * 0.06
                elif agent_name in {"attractor", "disruptor"}:
                    if zone_role in {"reserve", "anchor"}:
                        zone_seed_bonus -= zone_boundary * (0.10 * low_perm + 0.04)
                    elif zone_role == "tension":
                        zone_seed_bonus += zone_boundary * (0.05 * high_perm + 0.02)

            frontier_order = 0.5 * (1.0 - dominance)
            frontier_chaos = 0.5 * (1.0 + dominance)

            if faction == "order":
                score = 0.45 * tension + 0.30 * (1.0 - coverage) + 0.25 * frontier_order
                score += (
                    0.08 * controls["density"]
                    + 0.16 * controls["anchoring"]
                    + 0.08 * controls["continuity"]
                    + 0.05 * controls["openness"]
                    - 0.03 * controls["gesture_energy"]
                    + 0.14 * controls["anchoring"] * center_pull
                    + 0.08 * controls["openness"] * edge_clearance
                    + 0.06 * controls["continuity"] * center_pull
                    + 0.16 * (zone_bias - 1.0)
                    + zone_seed_bonus
                    + form_discipline
                    * (
                        0.08 * structure_bridge
                        + 0.03 * orientation_support
                        + 0.04 * center_pull
                        + 0.03 * center_lane
                        - 0.08 * low_coverage_penalty
                    )
                )
            elif faction == "chaos":
                score = 0.50 * tension + 0.20 * coverage + 0.30 * frontier_chaos
                score += (
                    0.08 * controls["density"]
                    + 0.15 * controls["directional_stress"]
                    + 0.11 * controls["gesture_energy"]
                    + 0.06 * controls["scale"]
                    - 0.04 * controls["anchoring"]
                    - 0.06 * controls["anchoring"] * center_pull
                    + 0.12 * (zone_bias - 1.0)
                    + zone_seed_bonus
                    - form_discipline * (0.03 * center_lane + 0.02 * structure_bridge)
                )
            else:
                score = 0.55 * tension + 0.25 * (1.0 - abs(dominance)) + 0.20 * (1.0 - coverage)
                score += (
                    0.07 * controls["density"]
                    + 0.05 * controls["overlap"]
                    + 0.05 * controls["continuity"]
                    + 0.04 * controls["gesture_energy"]
                    + 0.03 * controls["openness"]
                    + 0.06 * controls["anchoring"] * center_pull
                    + 0.04 * controls["openness"] * edge_clearance
                    + 0.14 * (zone_bias - 1.0)
                    + zone_seed_bonus
                    + form_discipline
                    * (
                        0.04 * structure_bridge
                        + 0.02 * orientation_support
                        + 0.03 * center_pull
                        + 0.02 * center_lane
                        - 0.05 * low_coverage_penalty
                    )
                )

            if score > best_score:
                best_score = score
                best = point

        return best if best is not None else (self.width_mm * 0.5, self.height_mm * 0.5)

    def _stamp_disc(self, point_mm: Point, radius_mm: float, intensity: float, direction: Point) -> None:
        cx, cy = self._to_pixel(point_mm)
        r_px = int(max(1, round(radius_mm * self.px_per_mm)))

        x0 = max(0, cx - r_px)
        x1 = min(self.width_px - 1, cx + r_px)
        y0 = max(0, cy - r_px)
        y1 = min(self.height_px - 1, cy + r_px)

        if x1 <= x0 or y1 <= y0:
            return

        ys, xs = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
        dx = xs - cx
        dy = ys - cy
        dist2 = (dx * dx + dy * dy).astype(np.float32)
        radius2 = float(r_px * r_px)

        mask = dist2 <= radius2
        if not np.any(mask):
            return

        falloff = np.zeros_like(dist2, dtype=np.float32)
        if r_px > 0:
            falloff[mask] = 1.0 - np.sqrt(dist2[mask]) / float(r_px)

        local = self.coverage[y0 : y1 + 1, x0 : x1 + 1]
        updated = np.clip(local[mask] + intensity * falloff[mask], 0.0, 1.0)
        local[mask] = updated

        touched = self.touched_turn[y0 : y1 + 1, x0 : x1 + 1]
        touched[mask] = self.turn

        dirx = self.dir_x[y0 : y1 + 1, x0 : x1 + 1]
        diry = self.dir_y[y0 : y1 + 1, x0 : x1 + 1]
        dirx[mask] = 0.82 * dirx[mask] + 0.18 * direction[0]
        diry[mask] = 0.82 * diry[mask] + 0.18 * direction[1]

    def _apply_influence(self, sampled_points: list[Point], faction: Faction, intensity: float) -> None:
        if not sampled_points:
            return

        stride = max(1, int(self.influence_cell_mm / max(1.0, self.config.brush_width_mm)))

        for idx in range(0, len(sampled_points), stride):
            bx, by = self._to_board(sampled_points[idx])
            if faction == "order":
                self.order_influence[by, bx] += intensity
            elif faction == "chaos":
                self.chaos_influence[by, bx] += intensity
            else:
                half = intensity * 0.5
                self.order_influence[by, bx] += half
                self.chaos_influence[by, bx] += half

    def apply_stroke(self, stroke: Stroke) -> None:
        if len(stroke.points) < 2:
            return

        sampled = resample_polyline(stroke.points, step_mm=max(0.5, stroke.width_mm * 0.35))
        if len(sampled) < 2:
            return

        radius = max(0.5, stroke.width_mm * 0.5)

        for idx, point in enumerate(sampled):
            prev_pt = sampled[idx - 1] if idx > 0 else sampled[idx]
            next_pt = sampled[idx + 1] if idx < len(sampled) - 1 else sampled[idx]
            tangent = normalize((next_pt[0] - prev_pt[0], next_pt[1] - prev_pt[1]))
            self._stamp_disc(point, radius, stroke.intensity, tangent)

        self._apply_influence(sampled, stroke.faction, stroke.intensity)
        stroke.turn = self.turn
        self.strokes.append(stroke)

    def stroke_features(self, stroke: Stroke) -> StrokeFeatures:
        sampled = resample_polyline(stroke.points, step_mm=max(1.0, stroke.width_mm))
        if len(sampled) < 2:
            return StrokeFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        cover_vals: list[float] = []
        tension_vals: list[float] = []
        age_vals: list[float] = []
        align_vals: list[float] = []
        dom_vals: list[float] = []

        for idx, point in enumerate(sampled):
            cover_vals.append(self.sample_coverage(point))
            tension_vals.append(self.sample_tension(point))
            age_vals.append(self.sample_scalar(self.age_norm, point))
            dom_vals.append(self.sample_dominance(point))

            prev_pt = sampled[idx - 1] if idx > 0 else sampled[idx]
            next_pt = sampled[idx + 1] if idx < len(sampled) - 1 else sampled[idx]
            tangent = normalize((next_pt[0] - prev_pt[0], next_pt[1] - prev_pt[1]))

            orient = self.sample_orientation(point)
            orient_unit = normalize(orient)
            if orient_unit == (0.0, 0.0) or tangent == (0.0, 0.0):
                align_vals.append(0.5)
            else:
                align_vals.append(abs(tangent[0] * orient_unit[0] + tangent[1] * orient_unit[1]))

        stroke_len = 0.0
        for i in range(1, len(sampled)):
            dx = sampled[i][0] - sampled[i - 1][0]
            dy = sampled[i][1] - sampled[i - 1][1]
            stroke_len += math.hypot(dx, dy)

        diag = math.hypot(self.width_mm, self.height_mm)
        length_norm = min(1.0, stroke_len / max(1e-6, diag * 0.28))

        return StrokeFeatures(
            coverage_mean=float(np.mean(cover_vals)),
            tension_mean=float(np.mean(tension_vals)),
            age_mean=float(np.mean(age_vals)),
            alignment_mean=float(np.mean(align_vals)),
            dominance_mean=float(np.mean(dom_vals)),
            length_norm=length_norm,
        )

    def coverage_ratio(self) -> float:
        return float(np.mean(self.coverage))

    def blend_external_tension(self, external_map: np.ndarray, strength: float) -> None:
        if external_map.shape != self.tension.shape:
            raise ValueError(
                f"External tension map shape {external_map.shape} does not match canvas shape {self.tension.shape}"
            )

        w = max(0.0, min(1.0, float(strength)))
        ext = np.clip(external_map.astype(np.float32), 0.0, 1.0)
        self.tension = np.clip((1.0 - w) * self.tension + w * ext, 0.0, 1.0).astype(np.float32)
