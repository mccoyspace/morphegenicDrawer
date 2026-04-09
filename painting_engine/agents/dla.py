from __future__ import annotations

import math

from ..config import EngineConfig, Faction
from ..geometry import normalize
from ..randomness import RandomLike
from ..state import CanvasState
from ..types import Point, Stroke
from .base import BaseAgent

GridPoint = tuple[int, int]


class DLAAgent(BaseAgent):
    """Sparse branching accretion using cluster-seeking random walkers."""

    def __init__(self, name: str, faction: Faction, config: EngineConfig) -> None:
        super().__init__(name=name, faction=faction, config=config)
        self._canvas_key: tuple[int, int] | None = None
        self._grid_w = 0
        self._grid_h = 0
        self._cell_mm = 0.0
        self._occupied: set[GridPoint] = set()
        self._cluster_points: list[GridPoint] = []
        self._center: tuple[float, float] = (0.0, 0.0)
        self._launch_radius = 0.0

    def phase_weight(self, phase: str, turn: int, total_turns: int) -> float:
        weights = {
            "seed": 0.46,
            "grow": 0.96,
            "disrupt": 1.02,
            "resolve": 0.66,
        }
        return weights.get(phase, 0.8)

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        self._ensure_initialized(state, rng)
        proposals: list[Stroke] = []
        for _ in range(max(1, count)):
            stroke = self._walk_and_stick(state, rng)
            if stroke is not None:
                proposals.append(stroke)
        return proposals

    def _ensure_initialized(self, state: CanvasState, rng: RandomLike) -> None:
        key = (int(state.width_mm), int(state.height_mm))
        if self._canvas_key == key and self._occupied:
            return

        self._canvas_key = key
        self._cell_mm = max(8.0, min(18.0, self.config.brush_width_mm * 5.0))
        self._grid_w = max(110, min(280, int(state.width_mm / self._cell_mm)))
        self._grid_h = max(110, min(280, int(state.height_mm / self._cell_mm)))
        self._occupied = set()
        self._cluster_points = []

        seed_count = max(3, min(8, int((state.width_mm * state.height_mm) / (1100.0 * 1100.0)) + 2))
        centers: list[GridPoint] = []
        for _ in range(seed_count):
            point = state.choose_seed_point(rng, faction="chaos", agent_name=self.name)
            cell = self._mm_to_grid(state, point)
            self._stick(cell)
            centers.append(cell)

        if centers:
            self._center = (
                sum(cell[0] for cell in centers) / len(centers),
                sum(cell[1] for cell in centers) / len(centers),
            )
        else:
            self._center = (0.5 * self._grid_w, 0.5 * self._grid_h)
        self._update_launch_radius()

    def _walk_and_stick(self, state: CanvasState, rng: RandomLike) -> Stroke | None:
        if not self._occupied:
            return None

        origin_point = state.choose_seed_point(rng, faction="chaos", agent_name=self.name)
        controls = self._control_profile(state, origin_point)
        radial_jitter = 3.0 + 6.0 * max(0.0, controls["scale"]) + 4.0 * max(0.0, controls["gesture_energy"])
        radius = min(max(self._launch_radius + radial_jitter, 6.0), 0.5 * max(self._grid_w, self._grid_h) - 3.0)
        angle = rng.uniform(0.0, math.tau)
        x = self._center[0] + math.cos(angle) * radius
        y = self._center[1] + math.sin(angle) * radius
        x = max(1.0, min(self._grid_w - 2.0, x))
        y = max(1.0, min(self._grid_h - 2.0, y))

        max_steps = max(
            60,
            min(
                260,
                int(
                    round(
                        120
                        + 40.0 * max(0.0, controls["branching"])
                        + 24.0 * max(0.0, controls["gesture_energy"])
                        - 24.0 * max(0.0, controls["continuity"])
                    )
                ),
            ),
        )

        path: list[GridPoint] = []
        for _ in range(max_steps):
            cell = (int(round(x)), int(round(y)))
            if not self._in_bounds(cell):
                break
            path.append(cell)

            if self._touches_cluster(cell):
                self._stick(cell)
                self._update_launch_radius()
                tail = self._path_tail(state, path, controls)
                if len(tail) < 3:
                    return None
                return Stroke(
                    points=tail,
                    width_mm=self._stroke_width(
                        rng,
                        0.44 + 0.04 * controls["branching"],
                        1.02 + 0.10 * controls["scale"] + 0.10 * controls["gesture_energy"],
                    ),
                    intensity=self._stroke_intensity(
                        rng,
                        0.52,
                        1.00 + 0.08 * controls["directional_stress"] + 0.08 * controls["gesture_energy"],
                    ),
                    agent_name=self.name,
                    faction=self.faction,
                )

            point_mm = self._grid_to_mm(state, (x, y))
            local = self._control_profile(state, point_mm)
            zone_role = state.sample_zone_role(point_mm)
            orient = normalize(state.sample_orientation(point_mm))
            toward_center = normalize((self._center[0] - x, self._center[1] - y))
            noise = normalize((rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)))
            heading = (
                (0.28 + 0.14 * max(0.0, local["anchoring"])) * toward_center[0]
                + (0.18 + 0.20 * max(0.0, local["directional_stress"])) * noise[0]
                + 0.16 * orient[0],
                (0.28 + 0.14 * max(0.0, local["anchoring"])) * toward_center[1]
                + (0.18 + 0.20 * max(0.0, local["directional_stress"])) * noise[1]
                + 0.16 * orient[1],
            )
            if zone_role in {"conduit", "tension"}:
                heading = (heading[0] + 0.12 * noise[0], heading[1] + 0.12 * noise[1])
            elif zone_role == "reserve":
                heading = (heading[0] + 0.10 * toward_center[0], heading[1] + 0.10 * toward_center[1])

            step = normalize(heading)
            if step == (0.0, 0.0):
                step = noise if noise != (0.0, 0.0) else (1.0, 0.0)
            x += step[0]
            y += step[1]
            x = max(1.0, min(self._grid_w - 2.0, x))
            y = max(1.0, min(self._grid_h - 2.0, y))

        return None

    def _path_tail(self, state: CanvasState, path: list[GridPoint], controls: dict[str, float]) -> list[Point]:
        tail_count = max(
            6,
            min(
                28,
                int(round(10 + 8.0 * max(0.0, controls["scale"]) + 6.0 * max(0.0, controls["gesture_energy"]))),
            ),
        )
        cells = path[-tail_count:]
        points = [self._grid_to_mm(state, (float(cell[0]), float(cell[1]))) for cell in cells]
        filtered: list[Point] = [points[0]]
        for point in points[1:]:
            prev = filtered[-1]
            if math.hypot(point[0] - prev[0], point[1] - prev[1]) >= self._cell_mm * 0.35:
                filtered.append(point)
        return filtered

    def _touches_cluster(self, cell: GridPoint) -> bool:
        if cell in self._occupied:
            return True
        for neighbor in self._neighbors(cell):
            if neighbor in self._occupied:
                return True
        return False

    def _stick(self, cell: GridPoint) -> None:
        if not self._in_bounds(cell) or cell in self._occupied:
            return
        self._occupied.add(cell)
        self._cluster_points.append(cell)
        self._center = (
            sum(point[0] for point in self._cluster_points) / len(self._cluster_points),
            sum(point[1] for point in self._cluster_points) / len(self._cluster_points),
        )

    def _update_launch_radius(self) -> None:
        if not self._cluster_points:
            self._launch_radius = min(self._grid_w, self._grid_h) * 0.18
            return
        radius = 4.0
        for point in self._cluster_points:
            radius = max(radius, math.hypot(point[0] - self._center[0], point[1] - self._center[1]))
        self._launch_radius = min(radius + 6.0, 0.5 * max(self._grid_w, self._grid_h) - 3.0)

    def _neighbors(self, cell: GridPoint) -> list[GridPoint]:
        x, y = cell
        return [
            (x - 1, y),
            (x + 1, y),
            (x, y - 1),
            (x, y + 1),
            (x - 1, y - 1),
            (x + 1, y - 1),
            (x - 1, y + 1),
            (x + 1, y + 1),
        ]

    def _in_bounds(self, cell: GridPoint) -> bool:
        x, y = cell
        return 0 <= x < self._grid_w and 0 <= y < self._grid_h

    def _mm_to_grid(self, state: CanvasState, point: Point) -> GridPoint:
        x = int((point[0] / max(1.0, state.width_mm)) * max(1, self._grid_w - 1))
        y = int((point[1] / max(1.0, state.height_mm)) * max(1, self._grid_h - 1))
        return (max(0, min(self._grid_w - 1, x)), max(0, min(self._grid_h - 1, y)))

    def _grid_to_mm(self, state: CanvasState, point: tuple[float, float]) -> Point:
        x = ((float(point[0]) + 0.5) / max(1.0, self._grid_w)) * state.width_mm
        y = ((float(point[1]) + 0.5) / max(1.0, self._grid_h)) * state.height_mm
        return state.clamp_point((x, y))
