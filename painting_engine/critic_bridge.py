from __future__ import annotations

import re
from typing import Any

MODULE_STAGE_MAP: dict[str, str] = {
    "01-balance": "layout",
    "02-shape": "layout",
    "03-form": "depth-form",
    "04-growth": "depth-form",
    "05-space": "depth-form",
    "06-light": "value",
    "07-color": "chromatic",
    "08-movement": "energy",
    "09-dynamics": "energy",
    "10-expression": "meaning",
}

SUPPLEMENTAL_ACTION_FALLBACKS: dict[str, list[str]] = {
    "01-balance": ["add_counterweight", "redistribute_weight"],
    "02-shape": ["normalize_group_internals", "increase_key_differentiators"],
    "03-form": ["clarify_plane_depth_separation", "stabilize_overlap_order"],
    "04-growth": ["retune_tension"],
    "05-space": ["simplify_contour", "reduce_conflicting_overlaps"],
    "08-movement": ["align_primary_motion_vectors"],
    "09-dynamics": ["retune_tension"],
    "10-expression": ["strengthen_symbolic_signal"],
}

ACTION_ID_RE = re.compile(r"^[a-z0-9_]+$")


def _safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _looks_like_action_id(value: Any) -> bool:
    token = _safe_text(value)
    return bool(token) and bool(ACTION_ID_RE.fullmatch(token))


def _represented_target_modules(actions: list[dict[str, Any]]) -> set[str]:
    return {
        _safe_text(item.get("target_module"))
        for item in actions
        if _safe_text(item.get("target_module"))
    }


def collect_supplemental_actions(
    response: dict[str, Any],
    *,
    max_actions_per_module: int = 2,
) -> list[dict[str, Any]]:
    guidance_actions = [row for row in _safe_list(response.get("guidance_actions")) if isinstance(row, dict)]
    represented_modules = _represented_target_modules(guidance_actions)

    score_rows = {
        _safe_text(row.get("chapter_id")): row
        for row in _safe_list(response.get("module_scores"))
        if isinstance(row, dict) and _safe_text(row.get("chapter_id"))
    }

    supplemental: list[dict[str, Any]] = []
    next_priority = len(guidance_actions) + 1
    for failing in _safe_list(response.get("failing_modules")):
        if not isinstance(failing, dict):
            continue
        chapter_id = _safe_text(failing.get("chapter_id"))
        if not chapter_id or chapter_id in represented_modules:
            continue
        row = _safe_dict(score_rows.get(chapter_id))
        suggested = [
            _safe_text(item)
            for item in _safe_list(row.get("suggested_edits"))
            if _looks_like_action_id(item)
        ][: max(1, int(max_actions_per_module))]
        if not suggested:
            suggested = SUPPLEMENTAL_ACTION_FALLBACKS.get(chapter_id, [])[: max(1, int(max_actions_per_module))]
        confidence = row.get("confidence", 0.82)
        source_module = _safe_text(row.get("module")) or chapter_id
        for action_id in suggested:
            supplemental.append(
                {
                    "action_id": action_id,
                    "priority": next_priority,
                    "target_module": chapter_id,
                    "direction": "adjust",
                    "confidence": confidence,
                    "reason": f"{source_module} score below threshold (supplemental)",
                    "source_module": source_module,
                }
            )
            next_priority += 1
        represented_modules.add(chapter_id)
    return supplemental


def infer_stage_id_from_critic_response(response: dict[str, Any] | None) -> str | None:
    if not isinstance(response, dict):
        return None
    explicit = _safe_text(response.get("stage_id"))
    if explicit:
        return explicit

    stage_counts: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    candidates: list[str] = []
    for action in _safe_list(response.get("guidance_actions")):
        if not isinstance(action, dict):
            continue
        target_module = _safe_text(action.get("target_module"))
        if target_module:
            candidates.append(target_module)
    for failing in _safe_list(response.get("failing_modules")):
        if not isinstance(failing, dict):
            continue
        chapter_id = _safe_text(failing.get("chapter_id"))
        if chapter_id:
            candidates.append(chapter_id)
    if not candidates:
        scored = [row for row in _safe_list(response.get("module_scores")) if isinstance(row, dict)]
        lowest = sorted(
            scored,
            key=lambda item: float(item.get("score", 999.0)),
        )[:2]
        for row in lowest:
            chapter_id = _safe_text(row.get("chapter_id"))
            if chapter_id:
                candidates.append(chapter_id)

    for index, chapter_id in enumerate(candidates):
        stage_id = MODULE_STAGE_MAP.get(chapter_id)
        if stage_id:
            stage_counts[stage_id] = stage_counts.get(stage_id, 0) + 1
            first_seen.setdefault(stage_id, index)

    if not stage_counts:
        return None
    return max(stage_counts.items(), key=lambda item: (item[1], -first_seen[item[0]]))[0]


def normalize_critic_response_to_guidance(
    response: dict[str, Any],
    *,
    source_run_id: str | None = None,
    response_path: str | None = None,
    stage_id: str | None = None,
    expires_after_turns: int | None = 8,
    intent: str | None = "critic-guided refinement",
) -> dict[str, Any]:
    source = _safe_dict(response.get("source"))
    resolved_stage_id = stage_id or infer_stage_id_from_critic_response(response)
    guidance_id_source = _safe_text(source_run_id or "critic-loop") or "critic-loop"
    primary_actions = [row for row in _safe_list(response.get("guidance_actions")) if isinstance(row, dict)]
    supplemental_actions = collect_supplemental_actions(response)
    guidance: dict[str, Any] = {
        "protocol_version": "generator-guidance/v1",
        "guidance_type": "generator_guidance",
        "guidance_id": f"critic-guidance-{guidance_id_source}",
        "source": {
            "system": "artcritic-core",
            "run_id": source_run_id,
            "critic_set": response.get("critic_set"),
            "metrics_path": source.get("metrics_path"),
            "response_path": response_path,
        },
        "mode": "advisory",
        "intent": intent,
        "stage_id": resolved_stage_id,
        "guidance_actions": primary_actions + supplemental_actions,
        "notes": "Normalized from artcritic-core evaluate-integration output with supplemental actions for uncovered failing modules.",
    }
    if expires_after_turns is not None:
        guidance["expires_after_turns"] = max(1, int(expires_after_turns))
    return guidance


def summarize_critic_scores(response: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(response, dict):
        return {}
    summary = _safe_dict(response.get("summary"))
    return {
        "aggregate_score": summary.get("aggregate_score"),
        "failing_modules": [
            str(item.get("chapter_id", "")).strip()
            for item in _safe_list(response.get("failing_modules"))
            if isinstance(item, dict) and str(item.get("chapter_id", "")).strip()
        ],
        "recommended_actions": [
            str(item.get("action_id", item.get("action", ""))).strip()
            for item in _safe_list(response.get("guidance_actions"))
            if isinstance(item, dict) and str(item.get("action_id", item.get("action", ""))).strip()
        ],
    }
