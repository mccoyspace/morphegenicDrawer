from __future__ import annotations

import math

from ..config import EngineConfig, Faction
from ..geometry import normalize
from ..randomness import RandomLike
from ..state import CanvasState
from ..types import Point, Stroke
from .base import BaseAgent

GridPoint = tuple[int, int]


class EdenAccretionAgent(BaseAgent):
    """Boundary accretion that grows compact masses and silhouette edges."""

    def __init__(self, name: str, faction: Faction, config: EngineConfig) -> None:
        super().__init__(name=name, faction=faction, config=config)
        self._canvas_key: tuple[int, int] | None = None
        self._grid_w = 0
        self._grid_h = 0
        self._cell_mm = 0.0
        self._occupied: set[GridPoint] = set()
        self._boundary: set[GridPoint] = set()

    def phase_weight(self, phase: str, turn: int, total_turns: int) -> float:
        weights = {
            "seed": 0.96,
            "grow": 1.08,
            "disrupt": 0.32,
            "resolve": 0.82,
        }
        return weights.get(phase, 0.8)

    def propose(self, state: CanvasState, count: int, rng: RandomLike) -> list[Stroke]:
        self._ensure_initialized(state, rng)
        proposals: list[Stroke] = []
        for _ in range(max(1, count)):
            stroke = self._grow_stroke(state, rng)
            if stroke is not None:
                proposals.append(stroke)
        return proposals

    def _ensure_initialized(self, state: CanvasState, rng: RandomLike) -> None:
        key = (int(state.width_mm), int(state.height_mm))
        if self._canvas_key == key and self._occupied:
            return

        self._canvas_key = key
        self._cell_mm = max(10.0, min(20.0, self.config.brush_width_mm * 6.0))
        self._grid_w = max(90, min(260, int(state.width_mm / self._cell_mm)))
        self._grid_h = max(90, min(260, int(state.height_mm / self._cell_mm)))
        self._occupied = set()
        self._boundary = set()

        seed_count = max(4, min(12, int((state.width_mm * state.height_mm) / (900.0 * 900.0)) + 3))
        for _ in range(seed_count):
            center = state.choose_seed_point(rng, faction="order", agent_name=self.name)
            controls = self._control_profile(state, center)
            cluster_size = max(
                1,
                min(
                    5,
                    int(
                        round(
                            2
                            + 1.4 * controls["anchoring"]
                            + 1.0 * controls["continuity"]
                            + 0.8 * controls["scale"]
                        )
                    ),
                ),
            )
            gx, gy = self._mm_to_grid(state, center)
            for dx in range(-cluster_size, cluster_size + 1):
                for dy in range(-cluster_size, cluster_size + 1):
                    if dx * dx + dy * dy > cluster_size * cluster_size:
                        continue
                    self._add_cell((gx + dx, gy + dy))

    def _grow_stroke(self, state: CanvasState, rng: RandomLike) -> Stroke | None:
        if not self._boundary:
            return None

        start = self._choose_boundary_cell(state, rng)
        if start is None:
            return None
        start_mm = self._grid_to_mm(state, start)
        controls = self._control_profile(state, start_mm)
        orient = normalize(state.sample_orientation(start_mm))
        zone_role = state.sample_zone_role(start_mm)

        n_steps = max(
            5,
            min(
                22,
                int(
                    round(
                        8
                        + 4.0 * controls["continuity"]
                        + 3.0 * controls["scale"]
                        + 2.0 * controls["anchoring"]
                        - 2.0 * controls["gesture_energy"]
                    )
                ),
            ),
        )

        chain: list[GridPoint] = []
        current = start
        for _ in range(n_steps):
            nxt = self._choose_growth_neighbor(current, state, rng, orient, controls)
            if nxt is None:
                break
            self._add_cell(nxt)
            chain.append(nxt)
            current = nxt
            if zone_role == "anchor" and len(chain) >= 6 and rng.random() < 0.18 + 0.08 * max(0.0, controls["continuity"]):
                break

        if len(chain) < 3:
            return None

        points = [self._grid_to_mm(state, cell) for cell in chain]
        filtered: list[Point] = [points[0]]
        for point in points[1:]:
            prev = filtered[-1]
            if math.hypot(point[0] - prev[0], point[1] - prev[1]) >= self._cell_mm * 0.40:
                filtered.append(point)
        if len(filtered) < 3:
            return None

        return Stroke(
            points=filtered,
            width_mm=self._stroke_width(
                rng,
                0.62 + 0.06 * controls["anchoring"] + 0.04 * controls["continuity"],
                1.26 + 0.12 * controls["scale"] - 0.06 * controls["openness"],
            ),
            intensity=self._stroke_intensity(
                rng,
                0.60,
                1.10 + 0.08 * controls["continuity"] + 0.06 * controls["anchoring"],
            ),
            agent_name=self.name,
            faction=self.faction,
        )

    def _choose_boundary_cell(self, state: CanvasState, rng: RandomLike) -> GridPoint | None:
        candidates = list(self._boundary)
        if not candidates:
            return None
        best = None
        best_score = -1e9
        sample_count = min(len(candidates), 32)
        for _ in range(sample_count):
            cell = candidates[rng.randint(0, len(candidates) - 1)]
            point = self._grid_to_mm(state, cell)
            controls = self._control_profile(state, point)
            zone_bias = state.sample_zone_module_bias(point, self.name)
            zone_boundary = state.sample_zone_boundary_proximity(point)
            zone_role = state.sample_zone_role(point)
            tension = state.sample_tension(point)
            coverage = state.sample_coverage(point)
            score = (
                0.42 * (1.0 - coverage)
                + 0.28 * tension
                + 0.18 * controls["anchoring"]
                + 0.12 * controls["continuity"]
                + 0.16 * (zone_bias - 1.0)
                + 0.06 * zone_boundary
            )
            if zone_role in {"anchor", "form", "counterweight"}:
                score += 0.08
            elif zone_role == "reserve":
                score -= 0.06
            if score > best_score:
                best_score = score
                best = cell
        return best

    def _choose_growth_neighbor(
        self,
        origin: GridPoint,
        state: CanvasState,
        rng: RandomLike,
        orient: Point,
        controls: dict[str, float],
    ) -> GridPoint | None:
        candidates: list[tuple[float, GridPoint]] = []
        for nx, ny in self._neighbors(origin):
            if not self._in_bounds((nx, ny)) or (nx, ny) in self._occupied:
                continue
            point = self._grid_to_mm(state, (nx, ny))
            zone_bias = state.sample_zone_module_bias(point, self.name)
            zone_role = state.sample_zone_role(point)
            zone_boundary = state.sample_zone_boundary_proximity(point)
            local = self._control_profile(state, point)
            occupied_neighbors = self._occupied_neighbor_count((nx, ny))
            openness = local["openness"]
            anchoring = local["anchoring"]
            continuity = local["continuity"]
            directional_stress = local["directional_stress"]
            direction = normalize((float(nx - origin[0]), float(ny - origin[1])))
            align = 0.0
            if orient != (0.0, 0.0) and direction != (0.0, 0.0):
                align = max(0.0, orient[0] * direction[0] + orient[1] * direction[1])

            score = (
                0.24 * occupied_neighbors
                + 0.18 * anchoring
                + 0.16 * continuity
                + 0.12 * align * max(0.0, directional_stress)
                + 0.16 * (zone_bias - 1.0)
                + 0.06 * zone_boundary
                - 0.08 * openness
            )
            if zone_role in {"form", "anchor"}:
                score += 0.08
            elif zone_role == "reserve":
                score -= 0.08
            score += rng.gauss(0.0, 0.05)
            candidates.append((score, (nx, ny)))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        top_n = max(1, min(4, len(candidates)))
        return candidates[rng.randint(0, top_n - 1)][1]

    def _add_cell(self, cell: GridPoint) -> None:
        if not self._in_bounds(cell):
            return
        self._occupied.add(cell)
        self._refresh_cell(cell)
        for neighbor in self._neighbors(cell):
            if self._in_bounds(neighbor) and neighbor in self._occupied:
                self._refresh_cell(neighbor)

    def _refresh_cell(self, cell: GridPoint) -> None:
        if cell not in self._occupied:
            self._boundary.discard(cell)
            return
        for neighbor in self._neighbors(cell):
            if self._in_bounds(neighbor) and neighbor not in self._occupied:
                self._boundary.add(cell)
                return
        self._boundary.discard(cell)

    def _occupied_neighbor_count(self, cell: GridPoint) -> int:
        return sum(1 for neighbor in self._neighbors(cell) if neighbor in self._occupied)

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

    def _grid_to_mm(self, state: CanvasState, cell: GridPoint) -> Point:
        x = ((float(cell[0]) + 0.5) / max(1.0, self._grid_w)) * state.width_mm
        y = ((float(cell[1]) + 0.5) / max(1.0, self._grid_h)) * state.height_mm
        return state.clamp_point((x, y))
