from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from .types import Point


@dataclass(frozen=True)
class TerritoryZone:
    zone_id: str
    role: str
    seed_mm: Point
    centroid_mm: Point
    x_mm: float
    y_mm: float
    width_mm: float
    height_mm: float
    area_ratio: float
    permeability: float
    control_targets: dict[str, float]
    module_weight_overrides: dict[str, float]

    def as_dict(self) -> dict[str, object]:
        return {
            "zone_id": self.zone_id,
            "role": self.role,
            "seed_mm": [round(float(self.seed_mm[0]), 3), round(float(self.seed_mm[1]), 3)],
            "centroid_mm": [round(float(self.centroid_mm[0]), 3), round(float(self.centroid_mm[1]), 3)],
            "x_mm": round(float(self.x_mm), 3),
            "y_mm": round(float(self.y_mm), 3),
            "width_mm": round(float(self.width_mm), 3),
            "height_mm": round(float(self.height_mm), 3),
            "area_ratio": round(float(self.area_ratio), 6),
            "permeability": round(float(self.permeability), 4),
            "control_targets": {k: round(float(v), 4) for k, v in self.control_targets.items()},
            "module_weight_overrides": {k: round(float(v), 4) for k, v in self.module_weight_overrides.items()},
        }


ROLE_LIBRARY: dict[str, dict[str, object]] = {
    "anchor": {
        "permeability": 0.34,
        "control_targets": {
            "anchoring": 0.34,
            "continuity": 0.20,
            "openness": 0.08,
            "scale": 0.06,
            "gesture_energy": -0.08,
        },
        "module_weight_overrides": {
            "structure": 1.12,
            "phyllotaxis": 1.28,
            "venation": 1.18,
            "differential": 1.10,
            "eden": 1.22,
            "rd_contour": 1.04,
            "field_contour": 1.14,
            "flow_advection": 0.96,
            "transition_field": 0.94,
            "dla": 0.84,
            "attractor": 0.90,
            "disruptor": 0.82,
        },
    },
    "counterweight": {
        "permeability": 0.42,
        "control_targets": {
            "anchoring": 0.24,
            "openness": 0.16,
            "scale": 0.10,
            "continuity": 0.10,
        },
        "module_weight_overrides": {
            "phyllotaxis": 1.24,
            "venation": 1.10,
            "differential": 1.08,
            "eden": 1.12,
            "field_contour": 1.10,
            "flow_advection": 1.02,
            "transition_field": 1.00,
            "dla": 0.96,
            "physarum": 1.04,
            "attractor": 0.94,
        },
    },
    "form": {
        "permeability": 0.38,
        "control_targets": {
            "continuity": 0.20,
            "openness": 0.12,
            "anchoring": 0.12,
            "overlap": -0.08,
            "scale": 0.08,
        },
        "module_weight_overrides": {
            "phyllotaxis": 1.10,
            "differential": 1.16,
            "eden": 1.24,
            "rd_contour": 1.14,
            "field_contour": 1.24,
            "flow_advection": 1.08,
            "transition_field": 1.10,
            "dla": 0.98,
            "venation": 1.08,
            "disruptor": 0.88,
        },
    },
    "field": {
        "permeability": 0.58,
        "control_targets": {
            "density": 0.08,
            "branching": 0.10,
            "gesture_energy": 0.08,
            "overlap": 0.06,
        },
        "module_weight_overrides": {
            "phyllotaxis": 0.98,
            "physarum": 1.18,
            "differential": 1.06,
            "dla": 1.12,
            "field_contour": 1.04,
            "flow_advection": 1.24,
            "transition_field": 1.18,
            "attractor": 1.02,
        },
    },
    "reserve": {
        "permeability": 0.26,
        "control_targets": {
            "openness": 0.34,
            "density": -0.18,
            "continuity": 0.10,
            "overlap": -0.16,
        },
        "module_weight_overrides": {
            "phyllotaxis": 0.86,
            "venation": 0.92,
            "differential": 0.92,
            "eden": 0.94,
            "field_contour": 0.98,
            "flow_advection": 0.82,
            "transition_field": 0.82,
            "dla": 0.78,
            "physarum": 0.88,
            "attractor": 0.82,
            "disruptor": 0.76,
        },
    },
    "tension": {
        "permeability": 0.62,
        "control_targets": {
            "directional_stress": 0.26,
            "gesture_energy": 0.18,
            "scale": 0.10,
            "continuity": -0.06,
        },
        "module_weight_overrides": {
            "phyllotaxis": 0.92,
            "dla": 1.20,
            "flow_advection": 1.34,
            "transition_field": 1.30,
            "attractor": 1.16,
            "disruptor": 1.14,
            "physarum": 1.06,
            "eden": 0.92,
            "field_contour": 0.96,
            "venation": 0.90,
        },
    },
    "conduit": {
        "permeability": 0.70,
        "control_targets": {
            "continuity": 0.22,
            "overlap": 0.10,
            "branching": 0.12,
            "scale": 0.08,
        },
        "module_weight_overrides": {
            "phyllotaxis": 0.94,
            "physarum": 1.16,
            "differential": 1.12,
            "dla": 1.24,
            "eden": 0.96,
            "rd_contour": 1.04,
            "field_contour": 1.14,
            "flow_advection": 1.28,
            "transition_field": 1.22,
        },
    },
}


def _grid_centers(board_w: int, board_h: int) -> np.ndarray:
    coords = []
    for by in range(board_h):
        for bx in range(board_w):
            coords.append((float(bx) + 0.5, float(by) + 0.5))
    return np.asarray(coords, dtype=np.float32)


def _initial_seeds(board_w: int, board_h: int, count: int, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    seeds: list[tuple[float, float]] = []
    cx = board_w * 0.5
    cy = board_h * 0.5
    center_jitter_x = rng.uniform(-board_w * 0.12, board_w * 0.12)
    center_jitter_y = rng.uniform(-board_h * 0.12, board_h * 0.12)
    seeds.append((max(0.5, min(board_w - 0.5, cx + center_jitter_x)), max(0.5, min(board_h - 0.5, cy + center_jitter_y))))

    while len(seeds) < count:
        x = rng.uniform(0.5, max(0.5, board_w - 0.5))
        y = rng.uniform(0.5, max(0.5, board_h - 0.5))
        if all((x - sx) ** 2 + (y - sy) ** 2 >= 2.0 for sx, sy in seeds):
            seeds.append((x, y))
    return np.asarray(seeds, dtype=np.float32)


def _assign_cells(coords: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    diff = coords[:, None, :] - seeds[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    return np.argmin(dist2, axis=1).astype(np.int32)


def _lloyd_relax(coords: np.ndarray, seeds: np.ndarray, iterations: int) -> tuple[np.ndarray, np.ndarray]:
    labels = _assign_cells(coords, seeds)
    for _ in range(max(0, iterations)):
        next_seeds = seeds.copy()
        for idx in range(len(seeds)):
            members = coords[labels == idx]
            if len(members) > 0:
                next_seeds[idx] = members.mean(axis=0)
        seeds = next_seeds
        labels = _assign_cells(coords, seeds)
    return seeds, labels


def _point_mm(x_cell: float, y_cell: float, cell_mm: float, width_mm: float, height_mm: float) -> Point:
    return (
        max(0.0, min(width_mm, x_cell * cell_mm)),
        max(0.0, min(height_mm, y_cell * cell_mm)),
    )


def _role_assignment(
    *,
    seeds: np.ndarray,
    labels: np.ndarray,
    board_w: int,
    board_h: int,
) -> list[str]:
    count = len(seeds)
    roles = ["form"] * count
    if count <= 0:
        return roles

    cx = board_w * 0.5
    cy = board_h * 0.5
    distances = []
    areas = []
    aspect_scores = []
    for idx in range(count):
        sx, sy = seeds[idx]
        distances.append(math.hypot(sx - cx, sy - cy))
        members = np.where(labels == idx)[0]
        areas.append(len(members))
        if len(members) > 0:
            ys = members // board_w
            xs = members % board_w
            span_x = max(1.0, float(xs.max() - xs.min() + 1))
            span_y = max(1.0, float(ys.max() - ys.min() + 1))
            aspect_scores.append(max(span_x / span_y, span_y / span_x))
        else:
            aspect_scores.append(1.0)

    remaining = set(range(count))
    anchor_idx = min(remaining, key=lambda idx: distances[idx])
    roles[anchor_idx] = "anchor"
    remaining.discard(anchor_idx)

    if remaining:
        counter_idx = max(remaining, key=lambda idx: distances[idx])
        roles[counter_idx] = "counterweight"
        remaining.discard(counter_idx)

    if remaining:
        reserve_idx = max(remaining, key=lambda idx: areas[idx])
        roles[reserve_idx] = "reserve"
        remaining.discard(reserve_idx)

    if remaining:
        tension_idx = max(remaining, key=lambda idx: distances[idx] * abs((seeds[idx][0] - cx) * (seeds[idx][1] - cy)))
        roles[tension_idx] = "tension"
        remaining.discard(tension_idx)

    if remaining:
        conduit_idx = max(remaining, key=lambda idx: aspect_scores[idx])
        roles[conduit_idx] = "conduit"
        remaining.discard(conduit_idx)

    remaining_sorted = sorted(remaining, key=lambda idx: distances[idx])
    for pos, idx in enumerate(remaining_sorted):
        roles[idx] = "form" if pos % 2 == 0 else "field"
    return roles


def build_territories(
    *,
    width_mm: float,
    height_mm: float,
    cell_mm: float,
    board_w: int,
    board_h: int,
    count: int,
    relax_iterations: int,
    seed: int,
) -> tuple[list[TerritoryZone], np.ndarray]:
    count = max(0, min(12, int(count)))
    if count <= 0:
        return [], np.full((board_h, board_w), -1, dtype=np.int32)

    coords = _grid_centers(board_w, board_h)
    seeds = _initial_seeds(board_w, board_h, count, seed)
    seeds, labels = _lloyd_relax(coords, seeds, relax_iterations)
    roles = _role_assignment(seeds=seeds, labels=labels, board_w=board_w, board_h=board_h)
    assignment = labels.reshape((board_h, board_w))

    zones: list[TerritoryZone] = []
    total_cells = max(1, board_w * board_h)
    for idx in range(count):
        members = np.where(assignment == idx)
        if len(members[0]) == 0:
            continue
        ys = members[0]
        xs = members[1]
        centroid_x = float(np.mean(xs) + 0.5)
        centroid_y = float(np.mean(ys) + 0.5)
        min_x = float(xs.min())
        max_x = float(xs.max() + 1)
        min_y = float(ys.min())
        max_y = float(ys.max() + 1)
        role = roles[idx]
        profile = ROLE_LIBRARY[role]
        zone = TerritoryZone(
            zone_id=f"zone-{idx + 1:02d}",
            role=role,
            seed_mm=_point_mm(float(seeds[idx][0]), float(seeds[idx][1]), cell_mm, width_mm, height_mm),
            centroid_mm=_point_mm(centroid_x, centroid_y, cell_mm, width_mm, height_mm),
            x_mm=max(0.0, min(width_mm, min_x * cell_mm)),
            y_mm=max(0.0, min(height_mm, min_y * cell_mm)),
            width_mm=max(cell_mm, min(width_mm, (max_x - min_x) * cell_mm)),
            height_mm=max(cell_mm, min(height_mm, (max_y - min_y) * cell_mm)),
            area_ratio=float(len(xs) / total_cells),
            permeability=float(profile["permeability"]),
            control_targets=dict(profile["control_targets"]),
            module_weight_overrides=dict(profile["module_weight_overrides"]),
        )
        zones.append(zone)

    return zones, assignment
