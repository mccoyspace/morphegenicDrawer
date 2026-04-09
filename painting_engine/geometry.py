from __future__ import annotations

import math

from .types import Point


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def polyline_length(points: list[Point]) -> float:
    if len(points) < 2:
        return 0.0
    return sum(distance(points[i - 1], points[i]) for i in range(1, len(points)))


def normalize(vec: Point) -> Point:
    mag = math.hypot(vec[0], vec[1])
    if mag < 1e-8:
        return (0.0, 0.0)
    return (vec[0] / mag, vec[1] / mag)


def rotate(vec: Point, radians: float) -> Point:
    c = math.cos(radians)
    s = math.sin(radians)
    return (vec[0] * c - vec[1] * s, vec[0] * s + vec[1] * c)


def resample_polyline(points: list[Point], step_mm: float) -> list[Point]:
    if len(points) <= 1:
        return points[:]

    step_mm = max(0.1, step_mm)
    out: list[Point] = [points[0]]
    carry = 0.0

    for idx in range(1, len(points)):
        x0, y0 = points[idx - 1]
        x1, y1 = points[idx]
        seg_len = distance((x0, y0), (x1, y1))
        if seg_len < 1e-9:
            continue

        dx = (x1 - x0) / seg_len
        dy = (y1 - y0) / seg_len
        pos = step_mm - carry

        while pos <= seg_len:
            out.append((x0 + dx * pos, y0 + dy * pos))
            pos += step_mm

        carry = max(0.0, seg_len - (pos - step_mm))

    if out[-1] != points[-1]:
        out.append(points[-1])
    return out


def decimate_polyline(points: list[Point], min_distance_mm: float) -> list[Point]:
    if len(points) <= 2:
        return points[:]

    min_distance_mm = max(0.05, min_distance_mm)
    filtered: list[Point] = [points[0]]

    for pt in points[1:-1]:
        if distance(filtered[-1], pt) >= min_distance_mm:
            filtered.append(pt)

    if distance(filtered[-1], points[-1]) >= min_distance_mm * 0.5:
        filtered.append(points[-1])

    if len(filtered) < 2:
        return [points[0], points[-1]]
    return filtered
