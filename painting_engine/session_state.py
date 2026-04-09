from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import Faction
from .state import CanvasState
from .types import Stroke


def serialize_stroke(stroke: Stroke) -> dict[str, Any]:
    return {
        "points": [[round(point[0], 4), round(point[1], 4)] for point in stroke.points],
        "width_mm": round(float(stroke.width_mm), 4),
        "intensity": round(float(stroke.intensity), 6),
        "agent_name": stroke.agent_name,
        "faction": stroke.faction,
        "stratum": stroke.stratum,
        "turn": int(stroke.turn),
        "score": round(float(stroke.score), 6),
        "metrics": {str(key): float(value) for key, value in stroke.metrics.items()},
    }


def deserialize_stroke(payload: dict[str, Any]) -> Stroke:
    points_raw = payload.get("points", [])
    points: list[tuple[float, float]] = []
    if isinstance(points_raw, list):
        for row in points_raw:
            if not isinstance(row, (list, tuple)) or len(row) < 2:
                continue
            try:
                points.append((float(row[0]), float(row[1])))
            except (TypeError, ValueError):
                continue

    faction_raw = str(payload.get("faction", "neutral")).strip()
    faction: Faction = "neutral"
    if faction_raw in ("order", "chaos", "neutral"):
        faction = faction_raw

    metrics_raw = payload.get("metrics", {})
    metrics: dict[str, float] = {}
    if isinstance(metrics_raw, dict):
        for key, value in metrics_raw.items():
            try:
                metrics[str(key)] = float(value)
            except (TypeError, ValueError):
                continue

    return Stroke(
        points=points,
        width_mm=float(payload.get("width_mm", 1.0)),
        intensity=float(payload.get("intensity", 0.34)),
        agent_name=str(payload.get("agent_name", "unknown")),
        faction=faction,
        stratum=str(payload.get("stratum", "field")).strip() or "field",
        turn=int(payload.get("turn", 0) or 0),
        score=float(payload.get("score", 0.0)),
        metrics=metrics,
    )


def load_session_payload(session_path: str | Path) -> dict[str, Any]:
    path = Path(session_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Session payload at '{path}' is not a JSON object")
    return payload


def session_turn_end(payload: dict[str, Any]) -> int:
    execution = payload.get("execution", {})
    if isinstance(execution, dict):
        turn_range = execution.get("turn_range", {})
        if isinstance(turn_range, dict):
            try:
                return max(0, int(turn_range.get("turn_end", 0) or 0))
            except (TypeError, ValueError):
                pass

    turns = payload.get("turns", [])
    if isinstance(turns, list):
        max_turn = 0
        for row in turns:
            if not isinstance(row, dict):
                continue
            try:
                max_turn = max(max_turn, int(row.get("turn", 0) or 0))
            except (TypeError, ValueError):
                continue
        if max_turn > 0:
            return max_turn

    strokes = payload.get("strokes", [])
    if isinstance(strokes, list):
        max_turn = 0
        for row in strokes:
            if not isinstance(row, dict):
                continue
            try:
                max_turn = max(max_turn, int(row.get("turn", 0) or 0))
            except (TypeError, ValueError):
                continue
        return max_turn

    return 0


def restore_state_from_session(
    state: CanvasState,
    payload: dict[str, Any],
) -> dict[str, Any]:
    strokes_raw = payload.get("strokes")
    if not isinstance(strokes_raw, list) or not strokes_raw:
        raise ValueError(
            "Session does not include reconstructible strokes. "
            "Use a session generated with history_version 3 or later."
        )

    restored: list[Stroke] = []
    max_turn = 0
    for item in strokes_raw:
        if not isinstance(item, dict):
            continue
        stroke = deserialize_stroke(item)
        if len(stroke.points) < 2:
            continue
        max_turn = max(max_turn, int(stroke.turn))
        state.turn = max(0, int(stroke.turn))
        state.apply_stroke(stroke)
        restored.append(stroke)

    state.turn = max_turn
    state.refresh_analysis_maps()
    return {
        "restored_stroke_count": len(restored),
        "restored_turn_end": max_turn,
        "source_run_id": payload.get("execution", {}).get("run_id")
        if isinstance(payload.get("execution"), dict)
        else None,
        "source_branch_id": payload.get("execution", {}).get("branch_id")
        if isinstance(payload.get("execution"), dict)
        else None,
    }
