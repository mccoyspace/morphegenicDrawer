from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import EngineConfig
from .state import CanvasState
from .types import Stroke

EPS = 1e-9

SUPPORTED_MODULE_IDS: tuple[str, ...] = (
    "01-balance",
    "02-shape",
    "03-form",
    "04-growth",
    "05-space",
    "08-movement",
    "09-dynamics",
    "10-expression",
)

PENDING_MODULE_IDS: tuple[str, ...] = (
    "06-light",
    "07-color",
)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / (denominator + EPS))


def _stroke_length(points: list[tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    total = 0.0
    for idx in range(1, len(points)):
        x0, y0 = points[idx - 1]
        x1, y1 = points[idx]
        total += math.hypot(x1 - x0, y1 - y0)
    return total


def _round_metrics(metrics: dict[str, float], digits: int = 4) -> dict[str, float]:
    return {key: round(float(value), digits) for key, value in metrics.items()}


def _collect_stroke_stats(
    committed: list[Stroke],
    config: EngineConfig,
    *,
    turn_count_completed: int | None = None,
) -> dict[str, float]:
    width = max(1.0, _safe_float(config.width_mm, 1.0))
    height = max(1.0, _safe_float(config.height_mm, 1.0))
    diag = max(1.0, math.hypot(width, height))

    alignments: list[float] = []
    tensions: list[float] = []
    dominances: list[float] = []
    overlaps: list[float] = []
    intensities: list[float] = []
    scores: list[float] = []
    lengths: list[float] = []
    start_points: list[tuple[float, float]] = []
    end_points: list[tuple[float, float]] = []
    mid_points: list[tuple[float, float]] = []
    points: list[tuple[float, float]] = []
    turns: list[int] = []
    order_count = 0
    chaos_count = 0
    neutral_count = 0
    closure_hits = 0

    close_threshold = max(8.0, min(width, height) * 0.04)

    for stroke in committed:
        alignments.append(_safe_float(stroke.metrics.get("alignment", 0.5), 0.5))
        tensions.append(_safe_float(stroke.metrics.get("tension", 0.5), 0.5))
        dominances.append(_safe_float(stroke.metrics.get("dominance", 0.0), 0.0))
        overlaps.append(_safe_float(stroke.metrics.get("overlap_penalty", 0.0), 0.0))
        intensities.append(_safe_float(stroke.intensity, 0.0))
        scores.append(_safe_float(stroke.score, 0.5))
        turns.append(max(0, int(stroke.turn)))

        if stroke.faction == "order":
            order_count += 1
        elif stroke.faction == "chaos":
            chaos_count += 1
        else:
            neutral_count += 1

        pts: list[tuple[float, float]] = []
        for pt in stroke.points:
            if not isinstance(pt, (tuple, list)) or len(pt) != 2:
                continue
            pair = (_safe_float(pt[0], 0.0), _safe_float(pt[1], 0.0))
            pts.append(pair)
            points.append(pair)

        if not pts:
            continue

        start_points.append(pts[0])
        end_points.append(pts[-1])
        mid_points.append(pts[len(pts) // 2])
        lengths.append(_stroke_length(pts))

        if len(pts) >= 2:
            x0, y0 = pts[0]
            x1, y1 = pts[-1]
            if math.hypot(x1 - x0, y1 - y0) <= close_threshold:
                closure_hits += 1

    stroke_count = len(committed)
    mean_len = sum(lengths) / max(1, len(lengths))
    if mean_len > EPS:
        len_variance = sum((val - mean_len) ** 2 for val in lengths) / max(1, len(lengths))
        length_cv = math.sqrt(len_variance) / mean_len
    else:
        length_cv = 0.0

    if points:
        xs = [pt[0] for pt in points]
        ys = [pt[1] for pt in points]
        bbox_area_ratio = _clamp(((max(xs) - min(xs)) * (max(ys) - min(ys))) / max(1.0, width * height))
    else:
        bbox_area_ratio = 0.0

    start_end_gaps: list[float] = []
    for idx in range(1, len(start_points)):
        sx, sy = start_points[idx]
        ex, ey = end_points[idx - 1]
        start_end_gaps.append(math.hypot(sx - ex, sy - ey) / diag)

    if start_end_gaps:
        continuity_proxy = _clamp(1.0 - (sum(start_end_gaps) / len(start_end_gaps)) / 0.18)
    else:
        continuity_proxy = 0.5

    order_ratio = order_count / max(1, stroke_count)
    chaos_ratio = chaos_count / max(1, stroke_count)
    neutral_ratio = neutral_count / max(1, stroke_count)
    faction_balance = _clamp(1.0 - max(abs(order_ratio - chaos_ratio), abs(neutral_ratio - 0.33)))

    if turn_count_completed and turn_count_completed > 0 and turns:
        mean_turn = sum(turns) / max(1, len(turns))
        late_turn_ratio = _clamp(mean_turn / float(turn_count_completed))
    else:
        late_turn_ratio = 0.5

    return {
        "stroke_count": float(stroke_count),
        "mean_alignment": _clamp(sum(alignments) / max(1, len(alignments))),
        "mean_tension": _clamp(sum(tensions) / max(1, len(tensions))),
        "mean_dominance_abs": _clamp(abs(sum(dominances) / max(1, len(dominances)))),
        "dominance_spread": _clamp(np.std(np.asarray(dominances, dtype=np.float32)) * 1.8 if dominances else 0.0),
        "mean_overlap_norm": _clamp((sum(overlaps) / max(1, len(overlaps))) / 0.2),
        "mean_intensity": _clamp(sum(intensities) / max(1, len(intensities))),
        "mean_score": _clamp(sum(scores) / max(1, len(scores))),
        "mean_length_norm": _clamp(mean_len / (diag * 0.24)),
        "length_cv_norm": _clamp(length_cv / 1.2),
        "bbox_area_ratio": bbox_area_ratio,
        "closure_ratio": _clamp(closure_hits / max(1, stroke_count)),
        "continuity_proxy": continuity_proxy,
        "order_ratio": _clamp(order_ratio),
        "chaos_ratio": _clamp(chaos_ratio),
        "neutral_ratio": _clamp(neutral_ratio),
        "faction_balance": faction_balance,
        "late_turn_ratio": late_turn_ratio,
    }


def _local_directional_consistency(dx: np.ndarray, dy: np.ndarray, grad: np.ndarray, *, block: int = 32) -> float:
    height, width = grad.shape
    weighted_consistency = 0.0
    total_weight = 0.0

    for y0 in range(0, height, block):
        y1 = min(y0 + block, height)
        for x0 in range(0, width, block):
            x1 = min(x0 + block, width)
            block_grad = grad[y0:y1, x0:x1]
            block_weight = float(block_grad.sum())
            if block_weight <= EPS:
                continue

            block_dx = dx[y0:y1, x0:x1]
            block_dy = dy[y0:y1, x0:x1]
            block_vx = block_dx / (block_grad + EPS)
            block_vy = block_dy / (block_grad + EPS)

            sx = float((block_vx * block_grad).sum())
            sy = float((block_vy * block_grad).sum())
            coherence = float(np.hypot(sx, sy) / (block_weight + EPS))

            weighted_consistency += coherence * block_weight
            total_weight += block_weight

    return _clamp(weighted_consistency / (total_weight + EPS))


def _build_field_features(
    *,
    state: CanvasState | None,
    committed: list[Stroke],
    coverage_ratio: float,
    config: EngineConfig,
    turn_count_completed: int | None = None,
) -> dict[str, float]:
    stroke_stats = _collect_stroke_stats(committed, config, turn_count_completed=turn_count_completed)

    if state is None:
        edge_pressure = 0.0
        if committed:
            edge_pressure = build_balance_metrics(
                committed=committed,
                coverage_ratio=coverage_ratio,
                config=config,
            )["edge_pressure"]

        figure_ground = build_shape_metrics(
            committed=committed,
            coverage_ratio=coverage_ratio,
            config=config,
        )["figure_ground_separation"]

        return {
            "coverage_ratio": _clamp(coverage_ratio),
            "centroid_offset_x": build_balance_metrics(
                committed=committed,
                coverage_ratio=coverage_ratio,
                config=config,
            )["centroid_offset_x"],
            "centroid_offset_y": build_balance_metrics(
                committed=committed,
                coverage_ratio=coverage_ratio,
                config=config,
            )["centroid_offset_y"],
            "mass_balance_lr": build_balance_metrics(
                committed=committed,
                coverage_ratio=coverage_ratio,
                config=config,
            )["mass_balance_lr"],
            "mass_balance_tb": build_balance_metrics(
                committed=committed,
                coverage_ratio=coverage_ratio,
                config=config,
            )["mass_balance_tb"],
            "anchor_strength": build_balance_metrics(
                committed=committed,
                coverage_ratio=coverage_ratio,
                config=config,
            )["anchor_strength"],
            "focal_competition": build_balance_metrics(
                committed=committed,
                coverage_ratio=coverage_ratio,
                config=config,
            )["focal_competition"],
            "focal_dominance": _clamp(1.0 - stroke_stats["faction_balance"] * 0.5),
            "edge_pressure": edge_pressure,
            "edge_density": _clamp(coverage_ratio * 8.0),
            "fragmentation": build_shape_metrics(
                committed=committed,
                coverage_ratio=coverage_ratio,
                config=config,
            )["fragmentation"],
            "junction_density": _clamp(stroke_stats["mean_overlap_norm"] * 0.7 + stroke_stats["closure_ratio"] * 0.3),
            "stroke_continuity": stroke_stats["continuity_proxy"],
            "anisotropy": _clamp(stroke_stats["mean_alignment"]),
            "orientation_entropy": _clamp(1.0 - stroke_stats["mean_alignment"] * 0.6),
            "flow_coherence": _clamp(stroke_stats["mean_alignment"] * 0.65 + stroke_stats["continuity_proxy"] * 0.35),
            "diagonal_energy": _clamp(stroke_stats["mean_tension"] * 0.6 + stroke_stats["length_cv_norm"] * 0.4),
            "contrast_proxy": _clamp(stroke_stats["mean_tension"] * 0.6 + (1.0 - stroke_stats["mean_overlap_norm"]) * 0.4),
            "local_contrast": _clamp(stroke_stats["length_cv_norm"] * 0.55 + stroke_stats["mean_tension"] * 0.45),
            "bright_ratio": _clamp(coverage_ratio * 2.0),
            "midtone_ratio": _clamp(1.0 - abs(coverage_ratio - 0.28) / 0.28),
            "negative_space": _clamp(1.0 - coverage_ratio * 1.5),
            "crowding_pressure": _clamp(coverage_ratio * 3.2 + stroke_stats["mean_overlap_norm"] * 0.35),
            "depth_layering": _clamp(stroke_stats["dominance_spread"] * 0.7 + stroke_stats["bbox_area_ratio"] * 0.3),
            "figure_ground_separation": figure_ground,
            "overlap_logic": _clamp((1.0 - stroke_stats["mean_overlap_norm"]) * 0.7 + stroke_stats["mean_alignment"] * 0.3),
            "occlusion_consistency": _clamp((1.0 - stroke_stats["mean_overlap_norm"]) * 0.65 + (1.0 - stroke_stats["dominance_spread"] * 0.5) * 0.35),
            "complexity": _clamp(stroke_stats["length_cv_norm"] * 0.4 + stroke_stats["bbox_area_ratio"] * 0.3 + coverage_ratio * 2.0 * 0.3),
            "rule_coherence": _clamp(stroke_stats["mean_alignment"] * 0.4 + (1.0 - stroke_stats["mean_overlap_norm"]) * 0.35 + stroke_stats["faction_balance"] * 0.25),
            "glare_noise": 0.0,
            "shadow_coherence": _clamp(1.0 - abs(coverage_ratio - 0.22) / 0.22),
            **stroke_stats,
        }

    coverage = np.clip(state.coverage.astype(np.float32), 0.0, 1.0)
    gray = 1.0 - coverage
    mass = coverage
    height, width = gray.shape

    x_axis = np.linspace(0.0, 1.0, width, dtype=np.float32)
    y_axis = np.linspace(0.0, 1.0, height, dtype=np.float32)
    x_grid, y_grid = np.meshgrid(x_axis, y_axis)

    mass_sum = float(mass.sum()) + EPS
    centroid_x = float((x_grid * mass).sum() / mass_sum)
    centroid_y = float((y_grid * mass).sum() / mass_sum)
    centroid_offset_x = _clamp((centroid_x - 0.5) * 2.0, -1.0, 1.0)
    centroid_offset_y = _clamp((centroid_y - 0.5) * 2.0, -1.0, 1.0)

    half_w = width // 2
    half_h = height // 2
    left_mass = float(mass[:, :half_w].sum())
    right_mass = float(mass[:, half_w:].sum())
    top_mass = float(mass[:half_h, :].sum())
    bottom_mass = float(mass[half_h:, :].sum())

    mass_balance_lr = _clamp(1.0 - _safe_div(abs(left_mass - right_mass), left_mass + right_mass))
    mass_balance_tb = _clamp(1.0 - _safe_div(abs(top_mass - bottom_mass), top_mass + bottom_mass))

    edge_mask = np.zeros_like(gray, dtype=np.float32)
    border_x = max(1, int(width * 0.08))
    border_y = max(1, int(height * 0.08))
    edge_mask[:border_y, :] = 1.0
    edge_mask[-border_y:, :] = 1.0
    edge_mask[:, :border_x] = 1.0
    edge_mask[:, -border_x:] = 1.0
    edge_pressure = _clamp(float((mass * edge_mask).sum() / mass_sum) * 1.6)

    center_dist = float(np.hypot(centroid_x - 0.5, centroid_y - 0.5))
    center_bias = _clamp(1.0 - (center_dist / 0.70710678))
    mean_overlap_norm = stroke_stats["mean_overlap_norm"]
    anchor_strength = _clamp((0.45 * center_bias) + (0.35 * (1.0 - edge_pressure)) + (0.20 * (1.0 - mean_overlap_norm)))

    cell_rows = 3
    cell_cols = 3
    row_edges = np.linspace(0, height, cell_rows + 1, dtype=int)
    col_edges = np.linspace(0, width, cell_cols + 1, dtype=int)
    cell_masses: list[float] = []
    for row_idx in range(cell_rows):
        for col_idx in range(cell_cols):
            cell = mass[row_edges[row_idx] : row_edges[row_idx + 1], col_edges[col_idx] : col_edges[col_idx + 1]]
            cell_masses.append(float(cell.sum()))
    cell_masses.sort(reverse=True)
    top1 = cell_masses[0] if cell_masses else 0.0
    top2 = cell_masses[1] if len(cell_masses) > 1 else 0.0
    top3 = cell_masses[2] if len(cell_masses) > 2 else 0.0
    focus_ratio = _safe_div(top1, top2 + EPS)
    focal_competition = _clamp(1.0 - _clamp((focus_ratio - 1.0) / 2.0))
    focal_dominance = _clamp(_safe_div(top1, top1 + top2 + top3))

    dx = np.diff(gray, axis=1, append=gray[:, -1:])
    dy = np.diff(gray, axis=0, append=gray[-1:, :])
    grad = np.sqrt((dx * dx) + (dy * dy))
    grad_mean = float(np.mean(grad))
    grad_std = float(np.std(grad))
    grad_norm = grad / (float(np.max(grad)) + EPS)
    edge_thresh = _clamp(float(np.mean(grad_norm) + (0.45 * np.std(grad_norm))), low=0.16, high=0.58)
    grad_edges = grad_norm >= edge_thresh
    edge_density = float(np.mean(grad_edges))

    edge_i = grad_edges.astype(np.int8)
    padded = np.pad(edge_i, 1, mode="constant")
    neighbor_count = (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    )
    stroke_pixels = float(edge_i.sum()) + EPS
    junction_density = float(np.sum((edge_i == 1) & (neighbor_count >= 4)) / stroke_pixels)
    stroke_continuity = float(np.sum((edge_i == 1) & (neighbor_count >= 2)) / stroke_pixels)
    fragmentation = _clamp((0.45 * edge_density) + (0.9 * junction_density))

    dir_x = state.dir_x.astype(np.float32)
    dir_y = state.dir_y.astype(np.float32)
    dir_mag = np.sqrt((dir_x * dir_x) + (dir_y * dir_y))
    dir_mask = dir_mag > 1e-4
    if np.any(dir_mask):
        dir_angles = np.arctan2(dir_y[dir_mask], dir_x[dir_mask])
        weights = (mass[dir_mask] + dir_mag[dir_mask]).astype(np.float64)
        hist, _ = np.histogram(dir_angles, bins=12, range=(-np.pi, np.pi), weights=weights)
        angle_weight = float(np.sum(weights))
        sx = float(np.sum((dir_x[dir_mask] / (dir_mag[dir_mask] + EPS)) * weights))
        sy = float(np.sum((dir_y[dir_mask] / (dir_mag[dir_mask] + EPS)) * weights))
        flow_coherence = _clamp(float(np.hypot(sx, sy) / (angle_weight + EPS)))
        angle_probs = hist.astype(np.float64)
        angle_probs = angle_probs / (float(angle_probs.sum()) + EPS)
        orientation_entropy = float(-(angle_probs * np.log(angle_probs + EPS)).sum() / np.log(12.0))
    else:
        flow_coherence = stroke_stats["mean_alignment"]
        orientation_entropy = _clamp(1.0 - stroke_stats["mean_alignment"] * 0.7)

    anisotropy = _clamp(1.0 - orientation_entropy)
    diagonal_energy = _clamp(float(np.mean(np.minimum(np.abs(dir_x), np.abs(dir_y)) / (np.maximum(np.abs(dir_x), np.abs(dir_y)) + EPS))) if np.any(dir_mask) else 0.0)

    p10, p50, p90 = np.percentile(gray, [10, 50, 90])
    value_range = float(p90 - p10)
    contrast_proxy = _clamp(value_range / 0.75)
    local_contrast = _clamp((grad_mean * 6.0) + (grad_std * 2.5))
    bright_ratio = float(np.mean(gray > 0.8))
    midtone_ratio = float(np.mean((gray >= 0.28) & (gray <= 0.72)))

    occupied_ratio = coverage_ratio
    empty_mask = (coverage < 0.02).astype(np.float32)
    grid_rows = 4
    grid_cols = 4
    row_edges = np.linspace(0, height, grid_rows + 1, dtype=int)
    col_edges = np.linspace(0, width, grid_cols + 1, dtype=int)
    empty_cells: list[float] = []
    for row_idx in range(grid_rows):
        for col_idx in range(grid_cols):
            y0 = row_edges[row_idx]
            y1 = row_edges[row_idx + 1]
            x0 = col_edges[col_idx]
            x1 = col_edges[col_idx + 1]
            empty_cells.append(float(np.mean(empty_mask[y0:y1, x0:x1])))
    empty_cells_arr = np.asarray(empty_cells, dtype=np.float32)
    empty_mean = float(np.mean(empty_cells_arr))
    empty_std = float(np.std(empty_cells_arr))
    void_extent = float(np.max(empty_cells_arr))
    void_balance = _clamp(1.0 - _safe_div(empty_std, 0.35))
    negative_space = _clamp((0.5 * empty_mean) + (0.3 * void_balance) + (0.2 * void_extent))
    crowding_pressure = _clamp((0.55 * occupied_ratio) + (0.25 * edge_density) + (0.2 * junction_density))

    thirds = np.array(
        [
            float(np.mean(gray[: max(1, height // 3), :])),
            float(np.mean(gray[height // 3 : (2 * height) // 3, :])),
            float(np.mean(gray[(2 * height) // 3 :, :])),
        ]
    )
    dominance_abs = np.abs(state.order_influence - state.chaos_influence)
    board_spread = float(np.std(dominance_abs)) if dominance_abs.size else 0.0
    depth_layering = _clamp(float(np.std(thirds)) * 6.0 + (0.12 * board_spread) + (0.15 * stroke_stats["dominance_spread"]) + (0.12 * contrast_proxy))

    figure_ground_separation = _clamp((0.55 * contrast_proxy) + (0.45 * (1.0 - fragmentation)))
    junction_target = 0.11
    junction_fit = _clamp(1.0 - (abs(junction_density - junction_target) / (junction_target + EPS)))
    overlap_logic = _clamp((0.35 * anisotropy) + (0.35 * junction_fit) + (0.3 * figure_ground_separation))
    occlusion_consistency = _clamp((0.5 * overlap_logic) + (0.3 * stroke_continuity) + (0.2 * (1.0 - fragmentation)))

    complexity = _clamp((0.45 * fragmentation) + (0.35 * local_contrast) + (0.2 * (1.0 - stroke_continuity)))
    rule_coherence = _clamp((0.4 * anisotropy) + (0.35 * stroke_continuity) + (0.25 * (1.0 - junction_density)))
    shadow_coherence = _clamp(1.0 - abs(float(np.mean(gray < 0.28)) - 0.22) / 0.22)
    glare_noise = 0.0

    return {
        "coverage_ratio": float(_clamp(coverage_ratio)),
        "centroid_offset_x": float(centroid_offset_x),
        "centroid_offset_y": float(centroid_offset_y),
        "mass_balance_lr": float(mass_balance_lr),
        "mass_balance_tb": float(mass_balance_tb),
        "anchor_strength": float(anchor_strength),
        "focal_competition": float(focal_competition),
        "focal_dominance": float(focal_dominance),
        "edge_pressure": float(edge_pressure),
        "edge_density": float(edge_density),
        "fragmentation": float(fragmentation),
        "junction_density": float(junction_density),
        "stroke_continuity": float(max(stroke_continuity, stroke_stats["continuity_proxy"])),
        "anisotropy": float(anisotropy),
        "orientation_entropy": float(orientation_entropy),
        "flow_coherence": float(max(flow_coherence, stroke_stats["mean_alignment"])),
        "diagonal_energy": float(max(diagonal_energy, stroke_stats["length_cv_norm"] * 0.6)),
        "contrast_proxy": float(max(contrast_proxy, stroke_stats["mean_tension"] * 0.55)),
        "local_contrast": float(max(local_contrast, stroke_stats["length_cv_norm"] * 0.5)),
        "bright_ratio": float(bright_ratio),
        "midtone_ratio": float(midtone_ratio),
        "negative_space": float(negative_space),
        "crowding_pressure": float(crowding_pressure),
        "depth_layering": float(depth_layering),
        "figure_ground_separation": float(figure_ground_separation),
        "overlap_logic": float(max(overlap_logic, (1.0 - mean_overlap_norm) * 0.7)),
        "occlusion_consistency": float(max(occlusion_consistency, (1.0 - mean_overlap_norm) * 0.65)),
        "complexity": float(max(complexity, stroke_stats["bbox_area_ratio"] * 0.4 + coverage_ratio * 1.8)),
        "rule_coherence": float(max(rule_coherence, stroke_stats["mean_alignment"] * 0.7)),
        "glare_noise": float(glare_noise),
        "shadow_coherence": float(shadow_coherence),
        **stroke_stats,
    }


def _build_module_metrics(features: dict[str, float]) -> dict[str, dict[str, float]]:
    mass_balance = _clamp((features["mass_balance_lr"] + features["mass_balance_tb"]) / 2.0)
    center_stability = _clamp(1.0 - math.hypot(features["centroid_offset_x"], features["centroid_offset_y"]) / 1.4142)

    contour_clarity = _clamp(
        (0.45 * features["contrast_proxy"])
        + (0.3 * features["stroke_continuity"])
        + (0.25 * (1.0 - features["fragmentation"]))
    )
    silhouette_strength = _clamp((0.6 * features["figure_ground_separation"]) + (0.4 * center_stability))
    closure_ratio = _clamp(
        (0.45 * (1.0 - features["fragmentation"]))
        + (0.35 * features["stroke_continuity"])
        + (0.2 * features["figure_ground_separation"])
    )
    shape_variety = _clamp(
        (0.4 * features["complexity"])
        + (0.25 * features["mean_length_norm"])
        + (0.2 * features["length_cv_norm"])
        + (0.15 * features["junction_density"])
    )
    scale_hierarchy = _clamp((0.55 * features["focal_dominance"]) + (0.45 * center_stability))

    overlap_legibility = _clamp((0.6 * features["occlusion_consistency"]) + (0.4 * features["stroke_continuity"]))
    depth_cues = _clamp(
        (0.38 * features["depth_layering"])
        + (0.24 * features["dominance_spread"])
        + (0.2 * overlap_legibility)
        + (0.18 * (1.0 - features["crowding_pressure"]))
    )
    perspective_consistency = _clamp(
        (0.46 * features["anisotropy"])
        + (0.28 * features["flow_coherence"])
        + (0.26 * (1.0 - features["fragmentation"]))
    )
    volumetric_coherence = _clamp(
        (0.34 * depth_cues)
        + (0.24 * overlap_legibility)
        + (0.24 * (1.0 - features["mean_overlap_norm"]))
        + (0.18 * features["anchor_strength"])
    )
    foreshortening_control = _clamp(
        (0.45 * features["flow_coherence"])
        + (0.25 * features["anisotropy"])
        + (0.15 * features["mean_length_norm"])
        + (0.15 * (1.0 - features["fragmentation"]))
    )
    flattening_pressure = _clamp(1.0 - depth_cues)

    structural_stability = _clamp((0.45 * mass_balance) + (0.3 * features["anchor_strength"]) + (0.25 * (1.0 - features["fragmentation"])))
    complexity_budget = _clamp((0.35 * features["complexity"]) + (0.35 * features["coverage_ratio"] * 2.2) + (0.3 * features["stroke_count"] / max(1.0, features["stroke_count"] + 12.0)))
    local_consistency = _clamp(
        (0.35 * features["stroke_continuity"])
        + (0.35 * features["flow_coherence"])
        + (0.30 * (1.0 - features["mean_overlap_norm"]))
    )
    exploration_diversity = _clamp((0.45 * shape_variety) + (0.35 * features["bbox_area_ratio"]) + (0.2 * (1.0 - features["orientation_entropy"])))
    refinement_discipline = _clamp((0.4 * (1.0 - features["mean_overlap_norm"])) + (0.35 * features["late_turn_ratio"]) + (0.25 * local_consistency))
    novelty_drift = _clamp((0.4 * features["fragmentation"]) + (0.35 * features["length_cv_norm"]) + (0.25 * (1.0 - features["faction_balance"])))
    rule_coherence = _clamp((0.5 * features["rule_coherence"]) + (0.3 * structural_stability) + (0.2 * local_consistency))

    negative_space_quality = _clamp(
        (0.45 * features["negative_space"])
        + (0.25 * (1.0 - features["crowding_pressure"]))
        + (0.2 * features["figure_ground_separation"])
        + (0.1 * (1.0 - features["edge_pressure"]))
    )
    spatial_tension = _clamp(
        (0.35 * features["diagonal_energy"])
        + (0.25 * (1.0 - center_stability))
        + (0.2 * features["junction_density"])
        + (0.2 * features["mean_tension"])
    )

    directional_diversity_fit = _clamp(1.0 - abs(features["orientation_entropy"] - 0.68) / 0.68)
    directional_flow = _clamp(
        (0.35 * features["flow_coherence"])
        + (0.2 * features["diagonal_energy"])
        + (0.2 * features["stroke_continuity"])
        + (0.15 * features["mean_tension"])
        + (0.1 * (1.0 - features["fragmentation"]))
    )
    vector_coherence = _clamp(
        (0.42 * features["flow_coherence"])
        + (0.22 * features["stroke_continuity"])
        + (0.18 * directional_diversity_fit)
        + (0.18 * features["anisotropy"])
    )
    rhythm_variation = _clamp(
        (0.45 * features["length_cv_norm"])
        + (0.25 * features["diagonal_energy"])
        + (0.3 * directional_diversity_fit)
    )
    continuity = _clamp(
        (0.45 * features["stroke_continuity"])
        + (0.3 * features["flow_coherence"])
        + (0.25 * features["continuity_proxy"])
    )
    momentum_build = _clamp((0.45 * features["diagonal_energy"]) + (0.25 * features["mean_length_norm"]) + (0.3 * features["mean_tension"]))
    friction_points = _clamp(
        (0.3 * features["fragmentation"])
        + (0.25 * features["junction_density"])
        + (0.2 * features["mean_overlap_norm"])
        + (0.25 * (1.0 - continuity))
    )
    static_drag = _clamp((0.45 * (1.0 - directional_flow)) + (0.3 * (1.0 - continuity)) + (0.25 * friction_points))

    force_vector_clarity = _clamp((0.62 * vector_coherence) + (0.38 * features["flow_coherence"]))
    counterforce_balance = _clamp((0.45 * mass_balance) + (0.25 * features["faction_balance"]) + (0.3 * (1.0 - abs(features["centroid_offset_x"]))))
    tension_distribution = _clamp((0.55 * features["mean_tension"]) + (0.25 * spatial_tension) + (0.2 * (1.0 - features["focal_competition"])))
    compression_expansion = _clamp((0.35 * features["diagonal_energy"]) + (0.3 * features["length_cv_norm"]) + (0.35 * features["contrast_proxy"]))
    rhythmic_impulse = _clamp((0.55 * rhythm_variation) + (0.45 * momentum_build))
    instability_noise = _clamp((0.55 * features["fragmentation"]) + (0.25 * features["mean_overlap_norm"]) + (0.2 * (1.0 - features["faction_balance"])))
    static_resistance = _clamp((0.55 * static_drag) + (0.25 * (1.0 - features["diagonal_energy"])) + (0.2 * (1.0 - features["mean_tension"])))

    intent_alignment_score = _clamp((0.3 * features["anchor_strength"]) + (0.25 * (1.0 - features["focal_competition"])) + (0.2 * features["faction_balance"]) + (0.25 * center_stability))
    structure_affect_coupling = _clamp((0.35 * structural_stability) + (0.35 * directional_flow) + (0.3 * _clamp(1.0 - abs(features["order_ratio"] - features["chaos_ratio"]))))
    symbolic_signal_clarity = _clamp((0.4 * silhouette_strength) + (0.25 * contour_clarity) + (0.35 * features["anchor_strength"]))
    expressive_priority_consistency = _clamp((0.55 * (1.0 - features["focal_competition"])) + (0.45 * structural_stability))
    theory_practice_coherence = _clamp((0.34 * rule_coherence) + (0.33 * volumetric_coherence) + (0.33 * directional_flow))
    narrative_emphasis_stability = _clamp((0.4 * continuity) + (0.35 * features["anchor_strength"]) + (0.25 * (1.0 - features["fragmentation"])))
    overliteralness_risk = _clamp((0.45 * features["closure_ratio"]) + (0.3 * features["focal_dominance"]) + (0.25 * (1.0 - shape_variety)))

    return {
        "01-balance": _round_metrics(
            {
                "centroid_offset_x": features["centroid_offset_x"],
                "centroid_offset_y": features["centroid_offset_y"],
                "mass_balance_lr": features["mass_balance_lr"],
                "mass_balance_tb": features["mass_balance_tb"],
                "anchor_strength": features["anchor_strength"],
                "focal_competition": features["focal_competition"],
                "edge_pressure": features["edge_pressure"],
            }
        ),
        "02-shape": _round_metrics(
            {
                "contour_clarity": contour_clarity,
                "silhouette_strength": silhouette_strength,
                "closure_ratio": features["closure_ratio"],
                "shape_variety": shape_variety,
                "figure_ground_separation": features["figure_ground_separation"],
                "fragmentation": features["fragmentation"],
                "scale_hierarchy": scale_hierarchy,
            }
        ),
        "03-form": _round_metrics(
            {
                "depth_cues": depth_cues,
                "overlap_legibility": overlap_legibility,
                "perspective_consistency": perspective_consistency,
                "volumetric_coherence": volumetric_coherence,
                "plane_separation": features["depth_layering"],
                "foreshortening_control": foreshortening_control,
                "flattening_pressure": flattening_pressure,
            }
        ),
        "04-growth": _round_metrics(
            {
                "structural_stability": structural_stability,
                "complexity_budget": complexity_budget,
                "local_consistency": local_consistency,
                "exploration_diversity": exploration_diversity,
                "refinement_discipline": refinement_discipline,
                "novelty_drift": novelty_drift,
                "rule_coherence": rule_coherence,
            }
        ),
        "05-space": _round_metrics(
            {
                "figure_ground_separation": features["figure_ground_separation"],
                "depth_layering": features["depth_layering"],
                "negative_space_quality": negative_space_quality,
                "spatial_tension": spatial_tension,
                "overlap_logic": features["overlap_logic"],
                "occlusion_consistency": features["occlusion_consistency"],
                "crowding_pressure": features["crowding_pressure"],
            }
        ),
        "08-movement": _round_metrics(
            {
                "directional_flow": directional_flow,
                "vector_coherence": vector_coherence,
                "rhythm_variation": rhythm_variation,
                "continuity": continuity,
                "momentum_build": momentum_build,
                "friction_points": friction_points,
                "static_drag": static_drag,
            }
        ),
        "09-dynamics": _round_metrics(
            {
                "force_vector_clarity": force_vector_clarity,
                "counterforce_balance": counterforce_balance,
                "tension_distribution": tension_distribution,
                "compression_expansion": compression_expansion,
                "rhythmic_impulse": rhythmic_impulse,
                "instability_noise": instability_noise,
                "static_resistance": static_resistance,
            }
        ),
        "10-expression": _round_metrics(
            {
                "intent_alignment_score": intent_alignment_score,
                "structure_affect_coupling": structure_affect_coupling,
                "symbolic_signal_clarity": symbolic_signal_clarity,
                "expressive_priority_consistency": expressive_priority_consistency,
                "theory_practice_coherence": theory_practice_coherence,
                "narrative_emphasis_stability": narrative_emphasis_stability,
                "overliteralness_risk": overliteralness_risk,
            }
        ),
    }


def build_balance_metrics(
    *,
    committed: list[Stroke],
    coverage_ratio: float,
    config: EngineConfig,
    state: CanvasState | None = None,
    turn_count_completed: int | None = None,
) -> dict[str, float]:
    features = _build_field_features(
        state=state,
        committed=committed,
        coverage_ratio=coverage_ratio,
        config=config,
        turn_count_completed=turn_count_completed,
    )
    return _build_module_metrics(features)["01-balance"]


def build_shape_metrics(
    *,
    committed: list[Stroke],
    coverage_ratio: float,
    config: EngineConfig,
    state: CanvasState | None = None,
    turn_count_completed: int | None = None,
) -> dict[str, float]:
    features = _build_field_features(
        state=state,
        committed=committed,
        coverage_ratio=coverage_ratio,
        config=config,
        turn_count_completed=turn_count_completed,
    )
    return _build_module_metrics(features)["02-shape"]


def build_metrics_by_module(
    *,
    committed: list[Stroke],
    coverage_ratio: float,
    config: EngineConfig,
    module_ids: tuple[str, ...] | None = None,
    state: CanvasState | None = None,
    turn_count_completed: int | None = None,
) -> dict[str, dict[str, float]]:
    requested = tuple(module_ids or SUPPORTED_MODULE_IDS)
    features = _build_field_features(
        state=state,
        committed=committed,
        coverage_ratio=coverage_ratio,
        config=config,
        turn_count_completed=turn_count_completed,
    )
    all_metrics = _build_module_metrics(features)
    return {module_id: all_metrics[module_id] for module_id in requested if module_id in all_metrics}


def build_paths_payload(
    *,
    committed: list[Stroke],
    config: EngineConfig,
    source_id: str = "morphogenesis-strokes",
) -> dict[str, Any]:
    strokes: list[dict[str, Any]] = []
    for index, stroke in enumerate(committed, start=1):
        points = []
        for x, y in stroke.points:
            points.append({"x": round(float(x), 4), "y": round(float(y), 4)})
        if len(points) < 2:
            continue

        tags = [
            f"agent:{stroke.agent_name}",
            f"faction:{stroke.faction}",
            f"stratum:{stroke.stratum}",
            f"turn:{int(stroke.turn)}",
        ]
        strokes.append(
            {
                "id": f"stroke-{index}",
                "points": points,
                "closed": False,
                "stroke_width": round(float(stroke.width_mm), 4),
                "opacity": round(_clamp(float(stroke.intensity), 0.0, 1.0), 4),
                "z_index": float(index),
                "tags": tags,
            }
        )

    return {
        "source_id": str(source_id).strip() or "morphogenesis-strokes",
        "source_kind": "stroke_collection",
        "canvas": {
            "width": float(config.width_mm),
            "height": float(config.height_mm),
            "units": "pixels",
            "origin": "top_left",
        },
        "strokes": strokes,
        "declared_targets_by_critic": {},
    }


def build_metrics_bundle(
    *,
    committed: list[Stroke],
    coverage_ratio: float,
    config: EngineConfig,
    run_id: str,
    style_pack: str,
    execution_mode: str,
    chunk_index: int,
    turn_count_completed: int,
    module_stats: dict[str, Any] | None = None,
    parent_run_id: str | None = None,
    branch_id: str | None = None,
    source: str = "run_painting.py",
    request_mode: str = "metrics",
    state: CanvasState | None = None,
) -> dict[str, Any]:
    metrics_by_module = build_metrics_by_module(
        committed=committed,
        coverage_ratio=coverage_ratio,
        config=config,
        state=state,
        turn_count_completed=turn_count_completed,
    )
    supported = sorted(metrics_by_module.keys())
    pending = sorted(module_id for module_id in PENDING_MODULE_IDS if module_id not in metrics_by_module)

    return {
        "protocol_version": "generator-metrics-bundle/v1",
        "bundle_type": "generator_metrics_bundle",
        "input_mode": request_mode,
        "source": {
            "generator": "morphogenesis-resources",
            "surface": source,
            "run_id": run_id,
            "parent_run_id": parent_run_id,
            "branch_id": branch_id,
            "execution_mode": execution_mode,
            "chunk_index": chunk_index,
            "style_pack": style_pack,
        },
        "canvas": {
            "width_mm": config.width_mm,
            "height_mm": config.height_mm,
            "brush_width_mm": config.brush_width_mm,
            "px_per_mm": config.px_per_mm,
        },
        "summary": {
            "stroke_count": len(committed),
            "coverage_ratio": round(_clamp(coverage_ratio, 0.0, 1.0), 6),
            "turn_count_completed": turn_count_completed,
            "territories": state.territory_summary() if state is not None and state.has_territories() else [],
        },
        "module_support": {
            "supported_module_ids": supported,
            "pending_module_ids": pending,
        },
        "module_stats": module_stats or {},
        "metrics_by_module": metrics_by_module,
    }


def build_paths_bundle(
    *,
    committed: list[Stroke],
    coverage_ratio: float,
    config: EngineConfig,
    run_id: str,
    style_pack: str,
    execution_mode: str,
    chunk_index: int,
    turn_count_completed: int,
    module_stats: dict[str, Any] | None = None,
    parent_run_id: str | None = None,
    branch_id: str | None = None,
    source: str = "run_painting.py",
    state: CanvasState | None = None,
) -> dict[str, Any]:
    payload = build_paths_payload(
        committed=committed,
        config=config,
        source_id=f"{run_id}-paths",
    )
    return {
        "protocol_version": "generator-path-bundle/v1",
        "bundle_type": "generator_path_bundle",
        "input_mode": "paths",
        "source": {
            "generator": "morphogenesis-resources",
            "surface": source,
            "run_id": run_id,
            "parent_run_id": parent_run_id,
            "branch_id": branch_id,
            "execution_mode": execution_mode,
            "chunk_index": chunk_index,
            "style_pack": style_pack,
        },
        "summary": {
            "stroke_count": len(payload["strokes"]),
            "coverage_ratio": round(_clamp(coverage_ratio, 0.0, 1.0), 6),
            "turn_count_completed": turn_count_completed,
            "territories": state.territory_summary() if state is not None and state.has_territories() else [],
        },
        "module_stats": module_stats or {},
        **payload,
    }
