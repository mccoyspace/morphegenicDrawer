from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
from typing import Any
from urllib import error, request

from .config import EngineConfig
from .critic_metrics import build_paths_payload
from .types import Stroke, TurnLog


STAGE_MODULES: dict[str, tuple[str, ...]] = {
    "layout": ("01-balance", "02-shape"),
    "depth-form": ("03-form", "05-space"),
    "value": ("06-light",),
    "chromatic": ("07-color",),
    "energy": ("08-movement", "09-dynamics"),
    "meaning": ("10-expression",),
}

STABILIZE_ACTIONS = {
    "add_counterweight",
    "redistribute_weight",
    "crop_reframe",
    "simplify_contour",
    "clarify_plane_depth_separation",
    "stabilize_projection_relations",
    "add_anchor",
}

ENERGIZE_ACTIONS = {
    "increase_diagonal_stress",
    "reconstruct_force_hierarchy",
    "preserve_energy_under_cleanup",
    "align_primary_motion_vectors",
    "retune_tension",
}

DENSIFY_ACTIONS = {
    "strengthen_overlap",
    "add_bridge_accent",
    "realign_primary_axes",
}

SIMPLIFY_ACTIONS = {
    "simplify_contour",
    "remove_low_value_variation",
    "retune_abstraction_level",
    "reduce_competing_foci",
    "prune_nonessential_detail",
}

PROBE_PROFILE_BONUS: dict[str, dict[str, float]] = {
    "01-balance": {"stabilize": 0.18, "balanced": 0.08, "energize": -0.12},
    "02-shape": {"stabilize": 0.12, "balanced": 0.1, "energize": -0.08},
}


@dataclass(frozen=True)
class ArnheimAdapterConfig:
    mode: str = "off"  # off | observe | assist
    base_url: str = "http://127.0.0.1:8010"
    intent: str = ""
    every_turns: int = 12
    max_edits: int = 3
    timeout_s: float = 1.5


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _stroke_length(points: list[tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    total = 0.0
    for idx in range(1, len(points)):
        x0, y0 = points[idx - 1]
        x1, y1 = points[idx]
        total += math.hypot(x1 - x0, y1 - y0)
    return total


class ArnheimAdapter:
    def __init__(self, config: ArnheimAdapterConfig) -> None:
        self.config = config
        self.last_error: str | None = None
        self.last_stage_id: str | None = None
        self.last_turn_evaluated: int = 0
        self.last_result: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []

    def info(self) -> dict[str, Any]:
        return {
            "mode": self.config.mode,
            "base_url": self.config.base_url,
            "intent": self.config.intent,
            "every_turns": self.config.every_turns,
            "max_edits": self.config.max_edits,
            "last_stage_id": self.last_stage_id,
            "last_turn_evaluated": self.last_turn_evaluated,
            "last_error": self.last_error,
            "event_count": len(self.events),
            "last_event": self.events[-1] if self.events else None,
        }

    def _stage_for_turn(self, *, turn: int, total_turns: int, phase: str) -> str:
        ratio = turn / max(1, total_turns)
        if phase == "seed":
            return "layout"
        if phase == "grow":
            if ratio < 0.45:
                return "depth-form"
            if ratio < 0.62:
                return "value"
            return "chromatic"
        if phase == "disrupt":
            return "energy"
        return "meaning"

    def _should_evaluate(self, *, turn: int, phase: str, stage_id: str) -> bool:
        if self.config.mode == "off":
            return False
        if turn == 1:
            return True
        if stage_id != self.last_stage_id:
            return True
        if phase in {"disrupt", "resolve"}:
            return True
        return (turn - self.last_turn_evaluated) >= max(1, self.config.every_turns)

    def _intent_alignment(self, profile: str, intent: str) -> float:
        base = 0.82
        text = intent.lower().strip()
        if not text:
            return base

        calm_words = ("calm", "quiet", "stable", "balanced", "meditative", "minimal")
        energy_words = ("dynamic", "chaotic", "aggressive", "tension", "energetic", "violent")

        if profile == "stabilize" and any(word in text for word in calm_words):
            return 0.95
        if profile == "energize" and any(word in text for word in energy_words):
            return 0.95
        if profile == "balanced":
            return 0.9
        return base

    def _build_balance_metrics(
        self,
        *,
        committed: list[Stroke],
        coverage_ratio: float,
        config: EngineConfig,
    ) -> dict[str, float]:
        width = max(1.0, _safe_float(config.width_mm, 1.0))
        height = max(1.0, _safe_float(config.height_mm, 1.0))

        points: list[tuple[float, float]] = []
        alignments: list[float] = []
        tensions: list[float] = []
        dominances: list[float] = []
        overlaps: list[float] = []

        for stroke in committed:
            alignments.append(_safe_float(stroke.metrics.get("alignment", 0.5), 0.5))
            tensions.append(_safe_float(stroke.metrics.get("tension", 0.5), 0.5))
            dominances.append(_safe_float(stroke.metrics.get("dominance", 0.0), 0.0))
            overlaps.append(_safe_float(stroke.metrics.get("overlap_penalty", 0.0), 0.0))

            for pt in stroke.points:
                if not isinstance(pt, (tuple, list)) or len(pt) != 2:
                    continue
                x = _safe_float(pt[0], 0.0)
                y = _safe_float(pt[1], 0.0)
                points.append((x, y))

        if not points:
            return {
                "centroid_offset_x": 0.0,
                "centroid_offset_y": 0.0,
                "mass_balance_lr": 0.5,
                "mass_balance_tb": 0.5,
                "anchor_strength": 0.5,
                "focal_competition": 0.5,
                "edge_pressure": _clamp(_safe_float(coverage_ratio, 0.0), 0.0, 1.0),
            }

        total = float(len(points))
        mean_x = sum(x for x, _ in points) / total
        mean_y = sum(y for _, y in points) / total

        centroid_offset_x = _clamp(((mean_x / width) - 0.5) * 2.0, -1.0, 1.0)
        centroid_offset_y = _clamp(((mean_y / height) - 0.5) * 2.0, -1.0, 1.0)

        left_count = sum(1 for x, _ in points if x <= (width * 0.5))
        right_count = len(points) - left_count
        top_count = sum(1 for _, y in points if y <= (height * 0.5))
        bottom_count = len(points) - top_count

        mass_balance_lr = 1.0 - (abs(left_count - right_count) / total)
        mass_balance_tb = 1.0 - (abs(top_count - bottom_count) / total)
        mass_balance_lr = _clamp(mass_balance_lr, 0.0, 1.0)
        mass_balance_tb = _clamp(mass_balance_tb, 0.0, 1.0)

        mean_align = _clamp(sum(alignments) / max(1, len(alignments)), 0.0, 1.0)
        mean_tension = _clamp(sum(tensions) / max(1, len(tensions)), 0.0, 1.0)
        mean_dominance_abs = _clamp(abs(sum(dominances) / max(1, len(dominances))), 0.0, 1.0)
        mean_overlap_norm = _clamp((sum(overlaps) / max(1, len(overlaps))) / 0.2, 0.0, 1.0)

        anchor_strength = _clamp(
            (0.55 * mean_align) + (0.30 * (1.0 - mean_dominance_abs)) + (0.15 * (1.0 - mean_overlap_norm)),
            0.0,
            1.0,
        )
        focal_competition = _clamp(
            (0.55 * mean_tension) + (0.30 * mean_overlap_norm) + (0.15 * mean_dominance_abs),
            0.0,
            1.0,
        )

        margin_x = width * 0.08
        margin_y = height * 0.08
        edge_hits = sum(
            1
            for x, y in points
            if x <= margin_x or x >= (width - margin_x) or y <= margin_y or y >= (height - margin_y)
        )
        edge_pressure = _clamp(edge_hits / total, 0.0, 1.0)

        return {
            "centroid_offset_x": round(centroid_offset_x, 4),
            "centroid_offset_y": round(centroid_offset_y, 4),
            "mass_balance_lr": round(mass_balance_lr, 4),
            "mass_balance_tb": round(mass_balance_tb, 4),
            "anchor_strength": round(anchor_strength, 4),
            "focal_competition": round(focal_competition, 4),
            "edge_pressure": round(edge_pressure, 4),
        }

    def _build_shape_metrics(
        self,
        *,
        committed: list[Stroke],
        coverage_ratio: float,
        config: EngineConfig,
    ) -> dict[str, float]:
        width = max(1.0, _safe_float(config.width_mm, 1.0))
        height = max(1.0, _safe_float(config.height_mm, 1.0))

        alignments: list[float] = []
        tensions: list[float] = []
        dominances: list[float] = []
        overlaps: list[float] = []
        lengths: list[float] = []
        closure_hits = 0

        close_threshold = max(8.0, min(width, height) * 0.04)

        for stroke in committed:
            alignments.append(_safe_float(stroke.metrics.get("alignment", 0.5), 0.5))
            tensions.append(_safe_float(stroke.metrics.get("tension", 0.5), 0.5))
            dominances.append(_safe_float(stroke.metrics.get("dominance", 0.0), 0.0))
            overlaps.append(_safe_float(stroke.metrics.get("overlap_penalty", 0.0), 0.0))

            pts: list[tuple[float, float]] = []
            for pt in stroke.points:
                if not isinstance(pt, (tuple, list)) or len(pt) != 2:
                    continue
                pts.append((_safe_float(pt[0], 0.0), _safe_float(pt[1], 0.0)))

            lengths.append(_stroke_length(pts))
            if len(pts) >= 2:
                x0, y0 = pts[0]
                x1, y1 = pts[-1]
                if math.hypot(x1 - x0, y1 - y0) <= close_threshold:
                    closure_hits += 1

        if not committed:
            return {
                "contour_clarity": 0.5,
                "silhouette_strength": 0.5,
                "closure_ratio": 0.5,
                "shape_variety": 0.5,
                "figure_ground_separation": 0.5,
                "fragmentation": _clamp(_safe_float(coverage_ratio, 0.0), 0.0, 1.0),
                "scale_hierarchy": 0.5,
            }

        mean_align = _clamp(sum(alignments) / max(1, len(alignments)), 0.0, 1.0)
        mean_tension = _clamp(sum(tensions) / max(1, len(tensions)), 0.0, 1.0)
        mean_dominance_abs = _clamp(abs(sum(dominances) / max(1, len(dominances))), 0.0, 1.0)
        mean_overlap_norm = _clamp((sum(overlaps) / max(1, len(overlaps))) / 0.2, 0.0, 1.0)

        contour_clarity = _clamp(0.55 * mean_align + 0.25 * (1.0 - mean_overlap_norm) + 0.20 * (1.0 - mean_tension), 0.0, 1.0)
        silhouette_strength = _clamp(0.45 * (1.0 - mean_overlap_norm) + 0.35 * (1.0 - mean_dominance_abs) + 0.20 * contour_clarity, 0.0, 1.0)
        closure_ratio = _clamp(closure_hits / max(1, len(committed)), 0.0, 1.0)

        mean_len = sum(lengths) / max(1, len(lengths))
        if mean_len > 1e-6:
            variance = sum((val - mean_len) ** 2 for val in lengths) / max(1, len(lengths))
            coeff_var = math.sqrt(variance) / mean_len
        else:
            coeff_var = 0.0
        shape_variety = _clamp(coeff_var / 1.2, 0.0, 1.0)

        figure_ground_separation = _clamp(0.50 * (1.0 - mean_overlap_norm) + 0.30 * (1.0 - _clamp(coverage_ratio, 0.0, 1.0)) + 0.20 * contour_clarity, 0.0, 1.0)
        fragmentation = _clamp(0.45 * mean_overlap_norm + 0.35 * _clamp(coverage_ratio, 0.0, 1.0) + 0.20 * mean_tension, 0.0, 1.0)
        scale_hierarchy = _clamp(0.65 * shape_variety + 0.35 * (1.0 - mean_overlap_norm), 0.0, 1.0)

        return {
            "contour_clarity": round(contour_clarity, 4),
            "silhouette_strength": round(silhouette_strength, 4),
            "closure_ratio": round(closure_ratio, 4),
            "shape_variety": round(shape_variety, 4),
            "figure_ground_separation": round(figure_ground_separation, 4),
            "fragmentation": round(fragmentation, 4),
            "scale_hierarchy": round(scale_hierarchy, 4),
        }

    def _request_critic_bundle(
        self,
        *,
        stage_id: str,
        paths_payload: dict[str, Any],
        intent: str,
    ) -> dict[str, Any]:
        base = self.config.base_url.rstrip("/")
        url = f"{base}/integrations/evaluate-paths"

        payload = {
            "stage_id": stage_id,
            "module_ids": list(STAGE_MODULES.get(stage_id, ())),
            "intent": intent,
            "include_advisory": False,
            "max_edits": self.config.max_edits,
            "critic_set": "arnheim_v1",
            "gate_mode": "exploratory",
            "calibration_profile": "none",
            "include_bundle_result": True,
            **paths_payload,
        }

        req = request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=self.config.timeout_s) as resp:  # noqa: S310 (internal/local endpoint)
                body = resp.read().decode("utf-8")
        except error.URLError as exc:
            raise RuntimeError(f"Arnheim path critic request failed: {exc}") from exc

        try:
            decoded = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Arnheim path critic response invalid JSON: {exc}") from exc

        if not isinstance(decoded, dict):
            raise RuntimeError("Arnheim path critic response is not a JSON object")

        return decoded

    def _build_candidates(
        self,
        *,
        stage_id: str,
        turn_log: TurnLog,
        committed: list[Stroke],
        coverage_ratio: float,
        intent: str,
        critic_bundle_probe: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        required_modules = STAGE_MODULES.get(stage_id, ())

        committed_scores = [_safe_float(s.score, 0.0) for s in committed]
        committed_align = [_safe_float(s.metrics.get("alignment", 0.5), 0.5) for s in committed]
        committed_tension = [_safe_float(s.metrics.get("tension", 0.5), 0.5) for s in committed]
        committed_overlap = [_safe_float(s.metrics.get("overlap_penalty", 0.0), 0.0) for s in committed]

        mean_score = sum(committed_scores) / max(1, len(committed_scores))
        mean_align = sum(committed_align) / max(1, len(committed_align))
        mean_tension = sum(committed_tension) / max(1, len(committed_tension))
        mean_overlap = sum(committed_overlap) / max(1, len(committed_overlap))

        # Evaluator outputs are near 0..1, so remap to Arnheim-style 0..4 scale.
        normalized_quality = _clamp(mean_score + 0.35, 0.0, 1.0)
        base_module_score = _clamp(1.4 + 2.2 * normalized_quality, 0.0, 4.0)
        confidence = _clamp(0.62 + 0.06 * len(committed), 0.55, 0.95)

        profiles = [
            {
                "id": "stabilize",
                "bias_shift": -0.12,
                "proposal_shift": -1,
                "commit_shift": -1,
                "constraint_penalty": 0.03,
                "default_edits": ["add_counterweight", "simplify_contour", "crop_reframe"],
            },
            {
                "id": "balanced",
                "bias_shift": -0.02,
                "proposal_shift": 0,
                "commit_shift": 0,
                "constraint_penalty": 0.02,
                "default_edits": ["redistribute_weight", "strengthen_overlap", "add_anchor"],
            },
            {
                "id": "energize",
                "bias_shift": 0.14,
                "proposal_shift": 1,
                "commit_shift": 1,
                "constraint_penalty": 0.05,
                "default_edits": [
                    "increase_diagonal_stress",
                    "reconstruct_force_hierarchy",
                    "align_primary_motion_vectors",
                ],
            },
        ]

        stage_bonus = {
            "layout": {"stabilize": 0.35, "balanced": 0.2, "energize": -0.1},
            "depth-form": {"stabilize": 0.28, "balanced": 0.2, "energize": -0.05},
            "value": {"stabilize": 0.16, "balanced": 0.2, "energize": 0.0},
            "chromatic": {"stabilize": 0.08, "balanced": 0.22, "energize": 0.06},
            "energy": {"stabilize": -0.18, "balanced": 0.2, "energize": 0.34},
            "meaning": {"stabilize": 0.14, "balanced": 0.24, "energize": 0.12},
        }

        stage_adjust = stage_bonus.get(stage_id, {})

        probe_module_results: dict[str, dict[str, Any]] = {}
        if isinstance(critic_bundle_probe, dict):
            bundle_result = critic_bundle_probe.get("bundle_result")
            probe_source = bundle_result if isinstance(bundle_result, dict) else critic_bundle_probe
            raw_rows = probe_source.get("module_results", [])
            if isinstance(raw_rows, list):
                for row in raw_rows:
                    if not isinstance(row, dict):
                        continue
                    chapter_id = str(row.get("chapter_id", "")).strip()
                    result = row.get("result")
                    if chapter_id and isinstance(result, dict):
                        probe_module_results[chapter_id] = result

        candidates: list[dict[str, Any]] = []
        for profile in profiles:
            profile_id = profile["id"]
            module_scores: dict[str, dict[str, Any]] = {}
            for chapter_id in required_modules:
                score = base_module_score + _safe_float(stage_adjust.get(profile_id, 0.0), 0.0)

                probe_result = probe_module_results.get(chapter_id)
                if probe_result is not None:
                    probe_score = _clamp(_safe_float(probe_result.get("rubric_score", score), score), 0.0, 4.0)
                    probe_conf = _clamp(_safe_float(probe_result.get("confidence", confidence), confidence), 0.0, 1.0)
                    raw_probe_edits = probe_result.get("suggested_edits", [])
                    probe_edits = [str(item).strip() for item in raw_probe_edits if str(item).strip()] if isinstance(raw_probe_edits, list) else []

                    profile_bonus = _safe_float(PROBE_PROFILE_BONUS.get(chapter_id, {}).get(profile_id, 0.0), 0.0)
                    score = _clamp(probe_score + profile_bonus + ((0.5 - coverage_ratio) * 0.1), 0.0, 4.0)

                    module_scores[chapter_id] = {
                        "score": round(score, 4),
                        "confidence": round(probe_conf, 4),
                        "suggested_edits": probe_edits or profile["default_edits"],
                    }
                    continue

                if chapter_id in {"01-balance", "02-shape"}:
                    score += (mean_align - 0.5) * 0.6
                    score += (0.5 - mean_tension) * 0.2
                elif chapter_id in {"08-movement", "09-dynamics"}:
                    score += (mean_tension - 0.5) * 0.7
                elif chapter_id in {"06-light", "07-color"}:
                    score += (0.5 - mean_overlap) * 0.3
                elif chapter_id in {"10-expression"}:
                    score += abs(mean_tension - 0.5) * 0.25

                score += (0.5 - coverage_ratio) * 0.25
                score = _clamp(score, 0.0, 4.0)

                module_scores[chapter_id] = {
                    "score": round(score, 4),
                    "confidence": round(confidence, 4),
                    "suggested_edits": profile["default_edits"],
                }

            candidates.append(
                {
                    "candidate_id": f"turn-{turn_log.turn}-{profile_id}",
                    "profile": profile_id,
                    "intent_alignment": round(self._intent_alignment(profile_id, intent), 4),
                    "constraint_penalty": profile["constraint_penalty"],
                    "control_patch": {
                        "order_chaos_bias_shift": profile["bias_shift"],
                        "proposals_per_agent_shift": profile["proposal_shift"],
                        "commits_per_turn_shift": profile["commit_shift"],
                    },
                    "module_scores": module_scores,
                }
            )

        return candidates

    def _request_stage_select(
        self,
        *,
        stage_id: str,
        candidates: list[dict[str, Any]],
        intent: str,
    ) -> dict[str, Any]:
        base = self.config.base_url.rstrip("/")
        url = f"{base}/orchestrator/stage-select"

        payload = {
            "stage_id": stage_id,
            "candidates": candidates,
            "max_edits": self.config.max_edits,
            "intent": intent,
        }

        req = request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=self.config.timeout_s) as resp:  # noqa: S310 (internal/local endpoint)
                body = resp.read().decode("utf-8")
        except error.URLError as exc:
            raise RuntimeError(f"Arnheim adapter request failed: {exc}") from exc

        try:
            decoded = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Arnheim adapter invalid JSON response: {exc}") from exc

        if not isinstance(decoded, dict):
            raise RuntimeError("Arnheim adapter response is not a JSON object")

        return decoded

    def _apply_recommended_edits(self, *, edits: list[dict[str, Any]], config: EngineConfig) -> dict[str, Any]:
        before = {
            "order_chaos_bias": float(config.order_chaos_bias),
            "proposals_per_agent": int(config.proposals_per_agent),
            "commits_per_turn": int(config.commits_per_turn),
        }

        bias = before["order_chaos_bias"]
        proposals = before["proposals_per_agent"]
        commits = before["commits_per_turn"]

        for item in edits:
            action = str(item.get("action", "")).strip()
            if not action:
                continue

            if action in STABILIZE_ACTIONS:
                bias -= 0.06
            if action in ENERGIZE_ACTIONS:
                bias += 0.06
            if action in DENSIFY_ACTIONS:
                proposals += 1
            if action in SIMPLIFY_ACTIONS:
                proposals -= 1

            if action in {"crop_reframe", "simplify_contour", "retune_abstraction_level"}:
                commits -= 1
            if action in {"increase_diagonal_stress", "reconstruct_force_hierarchy", "align_primary_motion_vectors"}:
                commits += 1

        bias = _clamp(bias, 0.0, 1.0)
        proposals = int(_clamp(float(proposals), 1.0, 16.0))
        commits = int(_clamp(float(commits), 1.0, 4.0))

        object.__setattr__(config, "order_chaos_bias", round(bias, 4))
        object.__setattr__(config, "proposals_per_agent", int(proposals))
        object.__setattr__(config, "commits_per_turn", int(commits))

        after = {
            "order_chaos_bias": float(config.order_chaos_bias),
            "proposals_per_agent": int(config.proposals_per_agent),
            "commits_per_turn": int(config.commits_per_turn),
        }

        return {
            "before": before,
            "after": after,
            "changed": before != after,
        }

    async def maybe_update(
        self,
        *,
        turn: int,
        total_turns: int,
        phase: str,
        turn_log: TurnLog,
        committed: list[Stroke],
        coverage_ratio: float,
        config: EngineConfig,
    ) -> dict[str, Any] | None:
        if self.config.mode == "off":
            return None

        stage_id = self._stage_for_turn(turn=turn, total_turns=total_turns, phase=phase)
        if not self._should_evaluate(turn=turn, phase=phase, stage_id=stage_id):
            return None

        critic_bundle_probe: dict[str, Any] | None = None
        critic_bundle_error: str | None = None
        paths_payload = build_paths_payload(
            committed=committed,
            config=config,
            source_id=f"turn-{turn}-{stage_id}",
        )

        if paths_payload.get("strokes"):
            try:
                critic_bundle_probe = await asyncio.to_thread(
                    self._request_critic_bundle,
                    stage_id=stage_id,
                    paths_payload=paths_payload,
                    intent=self.config.intent,
                )
            except Exception as exc:
                critic_bundle_error = str(exc)

        candidates = self._build_candidates(
            stage_id=stage_id,
            turn_log=turn_log,
            committed=committed,
            coverage_ratio=coverage_ratio,
            intent=self.config.intent,
            critic_bundle_probe=critic_bundle_probe,
        )

        event: dict[str, Any] = {
            "turn": turn,
            "phase": phase,
            "stage_id": stage_id,
            "mode": self.config.mode,
            "candidate_count": len(candidates),
        }

        if paths_payload.get("strokes"):
            event["critic_bundle_source"] = "api" if critic_bundle_probe is not None else "heuristic"
            event["critic_input_mode"] = "paths"
            event["critic_paths_stroke_count"] = len(paths_payload.get("strokes", []))
            if critic_bundle_probe is not None:
                bundle_result = critic_bundle_probe.get("bundle_result", {})
                event["critic_bundle"] = {
                    "stage_id": critic_bundle_probe.get("stage_id") or bundle_result.get("stage_id"),
                    "scored_modules": critic_bundle_probe.get("scored_modules", []),
                    "aggregate_score": critic_bundle_probe.get("summary", {}).get("aggregate_score"),
                    "gate_passed": critic_bundle_probe.get("summary", {}).get("gate_passed"),
                }
            if critic_bundle_error is not None:
                event["critic_bundle_error"] = critic_bundle_error

        try:
            response = await asyncio.to_thread(
                self._request_stage_select,
                stage_id=stage_id,
                candidates=candidates,
                intent=self.config.intent,
            )
        except Exception as exc:
            self.last_error = str(exc)
            event["error"] = self.last_error
            self.events.append(event)
            self.last_turn_evaluated = turn
            self.last_stage_id = stage_id
            return event

        self.last_error = None
        self.last_result = response
        self.last_turn_evaluated = turn
        self.last_stage_id = stage_id

        event["selected_candidate_id"] = response.get("selected_candidate_id")
        event["recommended_edits"] = response.get("recommended_edits", [])
        event["gate_threshold"] = response.get("gate_threshold")

        if self.config.mode == "assist":
            event["applied_controls"] = self._apply_recommended_edits(
                edits=event["recommended_edits"],
                config=config,
            )

        self.events.append(event)
        return event
