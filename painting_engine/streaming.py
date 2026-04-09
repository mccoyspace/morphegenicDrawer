from __future__ import annotations

from dataclasses import dataclass

from .geometry import decimate_polyline
from .types import Point, Stroke


@dataclass(frozen=True)
class RemoteStreamConfig:
    travel_rate_mm_min: int = 2400
    paint_rate_mm_min: int = 1200
    min_point_spacing_mm: float = 0.6
    invert_y: bool = True


def transform_work_xy(point: Point, canvas_height_mm: float, invert_y: bool) -> Point:
    if not invert_y:
        return point
    return (point[0], canvas_height_mm - point[1])


def remote_init_commands(config: RemoteStreamConfig) -> list[str]:
    # Remote clients should keep commands simple and let the GRBL server own Z behavior.
    return [
        "G21",
        "G90",
        "G54",
        f"F{int(config.paint_rate_mm_min)}",
        "M5",
    ]


def stroke_to_remote_commands(
    stroke: Stroke,
    *,
    canvas_height_mm: float,
    config: RemoteStreamConfig,
) -> list[str]:
    points = decimate_polyline(stroke.points, config.min_point_spacing_mm)
    if len(points) < 2:
        return []

    commands: list[str] = []
    sx, sy = transform_work_xy(points[0], canvas_height_mm, config.invert_y)
    commands.append(f"G0 X{sx:.3f} Y{sy:.3f} F{int(config.travel_rate_mm_min)}")
    commands.append("M3 S1")

    first = True
    for point in points[1:]:
        x, y = transform_work_xy(point, canvas_height_mm, config.invert_y)
        if first:
            commands.append(f"G1 X{x:.3f} Y{y:.3f} F{int(config.paint_rate_mm_min)}")
            first = False
        else:
            commands.append(f"G1 X{x:.3f} Y{y:.3f}")

    commands.append("M5")
    return commands
