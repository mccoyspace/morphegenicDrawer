from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from .config import EngineConfig, GCodeConfig
from .critic_metrics import build_metrics_bundle, build_paths_bundle
from .evaluator import ProposalEvaluator
from .feedback import FeedbackConfig, FeedbackController
from .gcode import export_gcode
from .geometry import decimate_polyline
from .guidance import (
    apply_guidance_to_config,
    materialize_guidance_for_state,
    resolve_guidance_payload,
)
from .plotter_ws import GRBLPlotterWSClient
from .preview import render_preview
from .randomness import RNGConfig, build_rng
from .scheduler import TurnScheduler
from .session_state import load_session_payload, restore_state_from_session, serialize_stroke
from .state import CanvasState
from .style_packs import STYLE_PACK_CHOICES, apply_style_pack_defaults, build_agents, phase_for_turn
from .streaming import RemoteStreamConfig, remote_init_commands, stroke_to_remote_commands
from .types import Stroke, TurnLog
from .arnheim_adapter import ArnheimAdapter, ArnheimAdapterConfig


@dataclass
class LiveRunRequest:
    width_mm: int = 2500
    height_mm: int = 2500
    turns: int = 160
    mode: str = "adversarial"
    order_chaos_bias: float = 0.5
    style_pack: str = "triad-v1"
    brush_width_mm: float = 2.0
    proposals_per_agent: int = 7
    commits_per_turn: int = 2
    zone_count: int = 0
    zone_relax_iterations: int = 0
    zone_blend: float = 0.0
    seed: int = 42

    stream_to_plotter: bool = False
    plotter_ws_url: str = "ws://127.0.0.1:8000/ws"
    queue_high_water: int = 120
    disable_remote_mode_on_finish: bool = True

    travel_rate_mm_min: int = 2400
    paint_rate_mm_min: int = 1200
    invert_y: bool = True
    min_point_spacing_mm: float = 0.6

    preview_point_spacing_mm: float = 4.0
    output_root: str = "output/live"

    rng_source: str = "local"
    entropy_latest_url: str = "http://192.168.1.194:8080/latest"
    entropy_timeout_s: float = 0.8
    entropy_refresh_draws: int = 96

    feedback_mode: str = "none"
    feedback_directory: str = "feedback_frames"
    feedback_every_turns: int = 8
    feedback_blend_strength: float = 0.22

    arnheim_mode: str = "off"
    arnheim_base_url: str = "http://127.0.0.1:8010"
    arnheim_intent: str = ""
    arnheim_every_turns: int = 12
    arnheim_max_edits: int = 3
    arnheim_timeout_s: float = 1.5

    run_id: str = ""
    parent_run_id: str = ""
    branch_id: str = ""
    execution_mode: str = "full-run"
    chunk_index: int = 0
    chunk_turns: int = 0
    emit_metrics_bundle: bool = True
    guidance: dict[str, Any] | None = None
    resume_from: str = ""
    freeze_strata: list[str] | None = None


def _parse_strata(raw: Any) -> list[str]:
    if isinstance(raw, list):
        values = raw
    else:
        values = str(raw or "").split(",")
    out: list[str] = []
    for value in values:
        item = str(value).strip()
        if item:
            out.append(item)
    return out


class MonitorHub:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self.clients:
            return

        encoded = json.dumps(payload)
        dead: list[WebSocket] = []
        for ws in self.clients:
            try:
                await ws.send_text(encoded)
            except Exception:
                dead.append(ws)

        for ws in dead:
            self.clients.discard(ws)


class LiveOrchestrator:
    def __init__(self, hub: MonitorHub) -> None:
        self.hub = hub
        self._run_task: asyncio.Task[None] | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._cancel_event = asyncio.Event()
        self._plotter_client: GRBLPlotterWSClient | None = None

        self.running = False
        self.last_error: str | None = None
        self.total_turns = 0
        self.current_turn = 0
        self.current_phase = "grow"
        self.style_pack = "triad-v1"
        self.coverage_ratio = 0.0
        self.strokes_committed = 0
        self.elapsed_s = 0.0
        self.eta_s: float | None = None
        self.last_turn_duration_s: float | None = None

        self.canvas_w = 2500
        self.canvas_h = 2500
        self.stroke_history: list[dict[str, Any]] = []
        self.plotter_status: dict[str, Any] = {}
        self.rng_info: dict[str, Any] = {}
        self.feedback_info: dict[str, Any] = {}
        self.arnheim_info: dict[str, Any] = {}
        self.module_names: list[str] = []
        self.module_stats: dict[str, Any] = self._empty_module_stats()
        self.last_completed_summary: dict[str, Any] | None = None
        self.current_run_id: str | None = None
        self.current_parent_run_id: str | None = None
        self.current_branch_id: str | None = None
        self.current_execution_mode: str = "full-run"
        self.current_chunk_index: int = 0
        self.current_resume_from: str | None = None
        self.current_frozen_strata: list[str] = []
        self.current_guidance: dict[str, Any] | None = None
        self.current_stratum_stats: dict[str, int] = {}
        self.current_territories: list[dict[str, Any]] = []

    def _empty_module_stats(self) -> dict[str, Any]:
        return {"proposed": {}, "committed": {}, "last_turn": {}}

    def _aggregate_stratum_stats(self, strokes: list[Stroke]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for stroke in strokes:
            stratum = str(getattr(stroke, "stratum", "field")).strip() or "field"
            counts[stratum] = counts.get(stratum, 0) + 1
        return counts

    def _merge_counts(self, totals: dict[str, int], delta: dict[str, int]) -> dict[str, int]:
        out = dict(totals)
        for key, value in delta.items():
            out[key] = int(out.get(key, 0)) + int(value)
        return out

    def _apply_turn_module_stats(self, log: TurnLog) -> None:
        self.module_stats["proposed"] = self._merge_counts(
            self.module_stats.get("proposed", {}),
            log.proposals_by_agent,
        )
        self.module_stats["committed"] = self._merge_counts(
            self.module_stats.get("committed", {}),
            log.committed_by_agent,
        )
        self.module_stats["last_turn"] = {
            "turn": log.turn,
            "phase": log.phase,
            "proposals_by_agent": log.proposals_by_agent,
            "committed_by_agent": log.committed_by_agent,
        }

    def _frozen(self, value: Any) -> Any:
        return copy.deepcopy(value)

    async def _heartbeat_loop(self) -> None:
        while self.running:
            await self.hub.broadcast(
                {
                    "type": "heartbeat",
                    "runtime": {
                        "running": self.running,
                        "current_turn": self.current_turn,
                        "total_turns": self.total_turns,
                        "phase": self.current_phase,
                        "elapsed_s": self.elapsed_s,
                        "eta_s": self.eta_s,
                        "last_turn_duration_s": self.last_turn_duration_s,
                        "strokes_committed": self.strokes_committed,
                        "coverage_ratio": self.coverage_ratio,
                    },
                }
            )
            await asyncio.sleep(0.45)

    def snapshot(self) -> dict[str, Any]:
        canvas = {
            "width": self.canvas_w,
            "height": self.canvas_h,
            "width_mm": self.canvas_w,
            "height_mm": self.canvas_h,
        }
        return {
            "type": "snapshot",
            "running": self.running,
            "run_id": self.current_run_id,
            "parent_run_id": self.current_parent_run_id,
            "branch_id": self.current_branch_id,
            "execution_mode": self.current_execution_mode,
            "chunk_index": self.current_chunk_index,
            "resume_from": self.current_resume_from,
            "frozen_strata": self.current_frozen_strata,
            "last_error": self.last_error,
            "total_turns": self.total_turns,
            "current_turn": self.current_turn,
            "current_phase": self.current_phase,
            "style_pack": self.style_pack,
            "coverage_ratio": self.coverage_ratio,
            "strokes_committed": self.strokes_committed,
            "elapsed_s": self.elapsed_s,
            "eta_s": self.eta_s,
            "last_turn_duration_s": self.last_turn_duration_s,
            "canvas": canvas,
            "strokes": self.stroke_history,
            "plotter_status": self.plotter_status,
            "rng": self.rng_info,
            "feedback": self.feedback_info,
            "arnheim": self.arnheim_info,
            "guidance": self._frozen(self.current_guidance),
            "module_names": self.module_names,
            "module_stats": self._frozen(self.module_stats),
            "stratum_stats": self._frozen(self.current_stratum_stats),
            "territories": self._frozen(self.current_territories),
            "last_completed_summary": self._frozen(self.last_completed_summary),
        }

    async def start(self, raw_request: dict[str, Any]) -> None:
        if self.running:
            raise RuntimeError("A run is already in progress")

        req = self._parse_request(raw_request)
        self._cancel_event = asyncio.Event()
        self._run_task = asyncio.create_task(self._run(req))

    async def stop(self) -> None:
        if not self.running:
            return

        self._cancel_event.set()

        if self._plotter_client is not None:
            try:
                await self._plotter_client.send({"type": "stop_stream"})
            except Exception:
                pass

        if self._run_task is not None:
            self._run_task.cancel()
            try:
                await self._run_task
            except asyncio.CancelledError:
                pass

    def clear_state(self) -> dict[str, Any]:
        if self.running:
            raise RuntimeError("Cannot clear state while run is active")

        self.last_error = None
        self.total_turns = 0
        self.current_turn = 0
        self.current_phase = "grow"
        self.coverage_ratio = 0.0
        self.strokes_committed = 0
        self.elapsed_s = 0.0
        self.eta_s = None
        self.last_turn_duration_s = None
        self.stroke_history = []
        self.rng_info = {}
        self.feedback_info = {}
        self.arnheim_info = {}
        self.module_names = []
        self.module_stats = self._empty_module_stats()
        self.last_completed_summary = None
        self.current_run_id = None
        self.current_parent_run_id = None
        self.current_branch_id = None
        self.current_execution_mode = "full-run"
        self.current_chunk_index = 0
        self.current_resume_from: str | None = None
        self.current_frozen_strata: list[str] = []
        self.current_guidance: dict[str, Any] | None = None
        self.current_stratum_stats: dict[str, int] = {}
        self.current_territories = []
        return self.snapshot()

    def _parse_request(self, raw: dict[str, Any]) -> LiveRunRequest:
        req = LiveRunRequest()

        req.width_mm = int(raw.get("width_mm", req.width_mm))
        req.height_mm = int(raw.get("height_mm", req.height_mm))
        req.turns = int(raw.get("turns", req.turns))
        req.mode = str(raw.get("mode", req.mode))
        req.order_chaos_bias = float(raw.get("order_chaos_bias", req.order_chaos_bias))
        req.style_pack = str(raw.get("style_pack", req.style_pack))
        req.brush_width_mm = float(raw.get("brush_width_mm", req.brush_width_mm))
        req.proposals_per_agent = int(raw.get("proposals_per_agent", req.proposals_per_agent))
        req.commits_per_turn = int(raw.get("commits_per_turn", req.commits_per_turn))
        req.zone_count = int(raw.get("zone_count", req.zone_count))
        req.zone_relax_iterations = int(raw.get("zone_relax_iterations", req.zone_relax_iterations))
        req.zone_blend = float(raw.get("zone_blend", req.zone_blend))
        req.seed = int(raw.get("seed", req.seed))

        req.stream_to_plotter = bool(raw.get("stream_to_plotter", req.stream_to_plotter))
        req.plotter_ws_url = str(raw.get("plotter_ws_url", req.plotter_ws_url))
        req.queue_high_water = int(raw.get("queue_high_water", req.queue_high_water))
        req.disable_remote_mode_on_finish = bool(
            raw.get("disable_remote_mode_on_finish", req.disable_remote_mode_on_finish)
        )

        req.travel_rate_mm_min = int(raw.get("travel_rate_mm_min", req.travel_rate_mm_min))
        req.paint_rate_mm_min = int(raw.get("paint_rate_mm_min", req.paint_rate_mm_min))
        req.invert_y = bool(raw.get("invert_y", req.invert_y))
        req.min_point_spacing_mm = float(raw.get("min_point_spacing_mm", req.min_point_spacing_mm))

        req.preview_point_spacing_mm = float(
            raw.get("preview_point_spacing_mm", req.preview_point_spacing_mm)
        )
        req.output_root = str(raw.get("output_root", req.output_root))

        req.rng_source = str(raw.get("rng_source", req.rng_source))
        req.entropy_latest_url = str(raw.get("entropy_latest_url", req.entropy_latest_url))
        req.entropy_timeout_s = float(raw.get("entropy_timeout_s", req.entropy_timeout_s))
        req.entropy_refresh_draws = int(raw.get("entropy_refresh_draws", req.entropy_refresh_draws))

        req.feedback_mode = str(raw.get("feedback_mode", req.feedback_mode))
        req.feedback_directory = str(raw.get("feedback_directory", req.feedback_directory))
        req.feedback_every_turns = int(raw.get("feedback_every_turns", req.feedback_every_turns))
        req.feedback_blend_strength = float(
            raw.get("feedback_blend_strength", req.feedback_blend_strength)
        )

        req.arnheim_mode = str(raw.get("arnheim_mode", req.arnheim_mode))
        req.arnheim_base_url = str(raw.get("arnheim_base_url", req.arnheim_base_url))
        req.arnheim_intent = str(raw.get("arnheim_intent", req.arnheim_intent))
        req.arnheim_every_turns = int(raw.get("arnheim_every_turns", req.arnheim_every_turns))
        req.arnheim_max_edits = int(raw.get("arnheim_max_edits", req.arnheim_max_edits))
        req.arnheim_timeout_s = float(raw.get("arnheim_timeout_s", req.arnheim_timeout_s))
        req.run_id = str(raw.get("run_id", req.run_id))
        req.parent_run_id = str(raw.get("parent_run_id", req.parent_run_id))
        req.branch_id = str(raw.get("branch_id", req.branch_id))
        req.execution_mode = str(raw.get("execution_mode", req.execution_mode))
        req.chunk_index = int(raw.get("chunk_index", req.chunk_index))
        req.chunk_turns = int(raw.get("chunk_turns", req.chunk_turns))
        req.emit_metrics_bundle = bool(raw.get("emit_metrics_bundle", req.emit_metrics_bundle))
        req.guidance = raw.get("guidance") if isinstance(raw.get("guidance"), dict) else None
        req.resume_from = str(raw.get("resume_from", req.resume_from))
        req.freeze_strata = _parse_strata(raw.get("freeze_strata", req.freeze_strata or []))

        req.width_mm = max(100, req.width_mm)
        req.height_mm = max(100, req.height_mm)
        req.turns = max(1, req.turns)
        req.order_chaos_bias = max(0.0, min(1.0, req.order_chaos_bias))
        req.brush_width_mm = max(0.1, req.brush_width_mm)
        req.proposals_per_agent = max(1, req.proposals_per_agent)
        req.commits_per_turn = max(1, req.commits_per_turn)
        req.queue_high_water = max(10, req.queue_high_water)
        req.min_point_spacing_mm = max(0.1, req.min_point_spacing_mm)
        req.preview_point_spacing_mm = max(0.5, req.preview_point_spacing_mm)
        req.entropy_timeout_s = max(0.1, req.entropy_timeout_s)
        req.entropy_refresh_draws = max(1, req.entropy_refresh_draws)
        req.feedback_every_turns = max(1, req.feedback_every_turns)
        req.feedback_blend_strength = max(0.0, min(1.0, req.feedback_blend_strength))

        req.arnheim_every_turns = max(1, req.arnheim_every_turns)
        req.arnheim_max_edits = max(1, min(10, req.arnheim_max_edits))
        req.arnheim_timeout_s = max(0.2, min(5.0, req.arnheim_timeout_s))
        req.chunk_index = max(0, req.chunk_index)
        req.chunk_turns = max(0, req.chunk_turns)
        if req.chunk_turns > 0:
            req.turns = req.chunk_turns

        if req.mode not in ("adversarial", "collaborative"):
            req.mode = "adversarial"
        if req.style_pack not in STYLE_PACK_CHOICES:
            req.style_pack = "triad-v1"
        if req.rng_source not in ("local", "entropy-auto", "entropy-only"):
            req.rng_source = "local"
        if req.feedback_mode not in ("none", "directory"):
            req.feedback_mode = "none"
        if req.arnheim_mode not in ("off", "observe", "assist"):
            req.arnheim_mode = "off"
        if req.execution_mode not in ("full-run", "chunk-run"):
            req.execution_mode = "chunk-run" if req.chunk_turns > 0 else "full-run"
        if not req.run_id.strip():
            req.run_id = f"run-{uuid.uuid4().hex[:12]}"

        return req

    async def _run(self, req: LiveRunRequest) -> None:
        self.running = True
        self.last_error = None
        self.total_turns = req.turns
        self.current_turn = 0
        self.current_phase = "grow"
        self.style_pack = req.style_pack
        self.current_run_id = req.run_id
        self.current_parent_run_id = req.parent_run_id or None
        self.current_branch_id = req.branch_id or None
        self.current_execution_mode = req.execution_mode
        self.current_chunk_index = req.chunk_index
        self.current_resume_from = req.resume_from or None
        self.current_frozen_strata = list(req.freeze_strata or [])
        self.coverage_ratio = 0.0
        self.strokes_committed = 0
        self.elapsed_s = 0.0
        self.eta_s = None
        self.last_turn_duration_s = None
        self.canvas_w = req.width_mm
        self.canvas_h = req.height_mm
        self.stroke_history = []
        self.rng_info = {}
        self.feedback_info = {}
        self.arnheim_info = {}
        self.module_stats = self._empty_module_stats()
        self.last_completed_summary = None
        self.current_guidance = None
        self.current_stratum_stats = {}
        self.current_territories = []

        config = EngineConfig(
            width_mm=req.width_mm,
            height_mm=req.height_mm,
            brush_width_mm=req.brush_width_mm,
            turns=req.turns,
            proposals_per_agent=req.proposals_per_agent,
            commits_per_turn=req.commits_per_turn,
            order_chaos_bias=req.order_chaos_bias,
            mode=req.mode,
            zone_count=max(0, int(req.zone_count)),
            zone_relax_iterations=max(0, int(req.zone_relax_iterations)),
            zone_blend=max(0.0, min(1.0, float(req.zone_blend))),
            seed=req.seed,
            output_dir=Path(req.output_root),
        )
        apply_style_pack_defaults(req.style_pack, config)
        resolved_guidance = resolve_guidance_payload(req.guidance, style_pack=req.style_pack)
        guidance_applied: list[dict[str, Any]] = []

        stream_cfg = RemoteStreamConfig(
            travel_rate_mm_min=req.travel_rate_mm_min,
            paint_rate_mm_min=req.paint_rate_mm_min,
            min_point_spacing_mm=req.min_point_spacing_mm,
            invert_y=req.invert_y,
        )

        gcode_cfg = GCodeConfig(
            travel_rate_mm_min=req.travel_rate_mm_min,
            paint_rate_mm_min=req.paint_rate_mm_min,
            invert_y=req.invert_y,
            min_point_spacing_mm=req.min_point_spacing_mm,
        )

        try:
            rng = build_rng(
                RNGConfig(
                    source=req.rng_source,
                    seed=req.seed,
                    entropy_latest_url=req.entropy_latest_url,
                    entropy_timeout_s=req.entropy_timeout_s,
                    entropy_refresh_draws=req.entropy_refresh_draws,
                )
            )
        except Exception as exc:
            self.last_error = str(exc)
            self.running = False
            await self.hub.broadcast({"type": "run_error", "error": str(exc)})
            await self.hub.broadcast({"type": "idle", "snapshot": self.snapshot()})
            return
        self.rng_info = rng.info() if hasattr(rng, "info") else {"type": "unknown"}

        feedback = FeedbackController(
            FeedbackConfig(
                mode=req.feedback_mode,
                directory=Path(req.feedback_directory),
                every_turns=req.feedback_every_turns,
                blend_strength=req.feedback_blend_strength,
            )
        )
        state = CanvasState(config)
        resumed_from: dict[str, Any] | None = None
        resumed_turn_end = 0
        if req.resume_from:
            prior_payload = load_session_payload(req.resume_from)
            resumed_from = restore_state_from_session(state, prior_payload)
            resumed_turn_end = int(resumed_from.get("restored_turn_end", 0) or 0)
            if not req.parent_run_id and resumed_from.get("source_run_id"):
                req.parent_run_id = str(resumed_from["source_run_id"])
                self.current_parent_run_id = req.parent_run_id
            if not req.branch_id:
                prior_branch = resumed_from.get("source_branch_id")
                inferred_branch = (
                    str(prior_branch).strip() if prior_branch is not None else ""
                ) or req.parent_run_id
                req.branch_id = inferred_branch or ""
                self.current_branch_id = req.branch_id or None
        if resolved_guidance:
            resolved_guidance = materialize_guidance_for_state(resolved_guidance, state)
            guidance_applied = apply_guidance_to_config(config, resolved_guidance)
            state.set_global_controls((resolved_guidance or {}).get("control_targets"))
            state.apply_regional_guidance(list(resolved_guidance.get("regional_directives", [])))
        else:
            state.set_global_controls(None)
        self.current_guidance = self._frozen(resolved_guidance)
        agents = build_agents(style_pack=req.style_pack, config=config)
        self.module_names = [a.name for a in agents]
        self.feedback_info = feedback.info()
        arnheim_adapter = ArnheimAdapter(
            ArnheimAdapterConfig(
                mode=req.arnheim_mode,
                base_url=req.arnheim_base_url,
                intent=req.arnheim_intent,
                every_turns=req.arnheim_every_turns,
                max_edits=req.arnheim_max_edits,
                timeout_s=req.arnheim_timeout_s,
            )
        )
        self.arnheim_info = arnheim_adapter.info()
        self.stroke_history = [self._serialize_stroke(stroke, req.preview_point_spacing_mm) for stroke in state.strokes]
        self.strokes_committed = len(state.strokes)
        self.coverage_ratio = state.coverage_ratio()
        self.current_territories = state.territory_boxes_with_coverage()
        self.current_turn = resumed_turn_end
        self.current_phase = phase_for_turn(
            req.style_pack,
            max(1, resumed_turn_end),
            max(1, resumed_turn_end + req.turns),
        )
        self.current_stratum_stats = self._aggregate_stratum_stats(state.strokes)

        await self.hub.broadcast(
            {
                "type": "run_started",
                "request": asdict(req),
                "execution": {
                    "run_id": req.run_id,
                    "parent_run_id": req.parent_run_id or None,
                    "branch_id": req.branch_id or None,
                    "execution_mode": req.execution_mode,
                    "chunk_index": req.chunk_index,
                    "turn_range": {
                        "turn_start": resumed_turn_end + 1,
                        "turn_end": resumed_turn_end + req.turns,
                    },
                    "resume_from": req.resume_from or None,
                    "frozen_strata": list(req.freeze_strata or []),
                    "continued_from": resumed_from,
                },
                "canvas": {
                    "width": req.width_mm,
                    "height": req.height_mm,
                    "width_mm": req.width_mm,
                    "height_mm": req.height_mm,
                },
                "strokes": self._frozen(self.stroke_history),
                "stratum_stats": self._frozen(self.current_stratum_stats),
                "guidance": self._frozen(resolved_guidance),
                "territories": self._frozen(self.current_territories),
            }
        )
        await self.hub.broadcast(
            {
                "type": "run_context",
                "style_pack": req.style_pack,
                "phase_schedule": "seed/grow/disrupt/resolve"
                if req.style_pack in ("triad-v1", "network-v1", "hybrid-v1", "territorial-v1", "scalar-v1", "accretion-v1", "phyllotaxis-v1", "advection-v1", "transitions-v1")
                else "grow",
                "modules": self.module_names,
                "rng": self.rng_info,
                "feedback": self.feedback_info,
                "arnheim": self.arnheim_info,
                "guidance": self._frozen(resolved_guidance),
                "territories": self._frozen(self.current_territories),
                "resume_from": req.resume_from or None,
                "frozen_strata": list(req.freeze_strata or []),
                "continued_from": resumed_from,
            }
        )
        scheduler = TurnScheduler(
            config=config,
            agents=agents,
            evaluator=ProposalEvaluator(config),
            rng=rng,
            before_turn_hook=feedback.before_turn,
            phase_fn=lambda turn, total: phase_for_turn(req.style_pack, turn, total),
            agent_weight_overrides=(resolved_guidance or {}).get("module_weight_overrides"),
            phase_biases=(resolved_guidance or {}).get("phase_biases"),
            frozen_strata=set(req.freeze_strata or []),
        )

        plotter = None
        self._plotter_client = None
        run_started_s = time.monotonic()
        last_turn_checkpoint_s = run_started_s
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

        try:
            if req.stream_to_plotter:
                plotter = GRBLPlotterWSClient(req.plotter_ws_url)
                plotter.add_callback(self._on_plotter_message)
                await plotter.connect()
                await plotter.ensure_remote_mode(True)

                for cmd in remote_init_commands(stream_cfg):
                    await plotter.enqueue_external_command(cmd, queue_high_water=req.queue_high_water)

                self._plotter_client = plotter

            turn_logs: list[dict[str, Any]] = []
            for log, committed in scheduler.iter_turns(
                state,
                turns=req.turns,
                start_turn=resumed_turn_end + 1,
                schedule_total_turns=resumed_turn_end + req.turns,
            ):
                if self._cancel_event.is_set():
                    raise asyncio.CancelledError

                now_s = time.monotonic()
                self.current_turn = log.turn
                self.current_phase = log.phase
                self.coverage_ratio = state.coverage_ratio()
                self.elapsed_s = now_s - run_started_s
                self.last_turn_duration_s = now_s - last_turn_checkpoint_s
                last_turn_checkpoint_s = now_s
                avg_turn_s = self.elapsed_s / max(1, log.turn)
                self.eta_s = max(0.0, (req.turns - log.turn) * avg_turn_s)
                self._apply_turn_module_stats(log)
                self.current_territories = state.territory_boxes_with_coverage()

                for stroke in committed:
                    if req.stream_to_plotter and plotter is not None:
                        commands = stroke_to_remote_commands(
                            stroke,
                            canvas_height_mm=req.height_mm,
                            config=stream_cfg,
                        )
                        for command in commands:
                            await plotter.enqueue_external_command(
                                command,
                                queue_high_water=req.queue_high_water,
                            )

                    serialized = self._serialize_stroke(stroke, req.preview_point_spacing_mm)
                    self.stroke_history.append(serialized)
                    self.strokes_committed += 1
                    self.current_stratum_stats[stroke.stratum] = (
                        int(self.current_stratum_stats.get(stroke.stratum, 0)) + 1
                    )

                    await self.hub.broadcast({"type": "stroke_committed", "stroke": serialized})
                    await asyncio.sleep(0)

                turn_data = {
                    "turn": log.turn,
                    "phase": log.phase,
                    "mode_faction": log.mode_faction,
                    "proposal_count": log.proposal_count,
                    "committed_count": log.committed_count,
                    "top_score": log.top_score,
                    "coverage_ratio": self.coverage_ratio,
                    "strokes_committed": self.strokes_committed,
                    "proposals_by_agent": self._frozen(log.proposals_by_agent),
                    "committed_by_agent": self._frozen(log.committed_by_agent),
                    "module_totals": self._frozen(self.module_stats),
                    "stratum_stats": self._frozen(self.current_stratum_stats),
                    "territories": self._frozen(self.current_territories),
                    "runtime": {
                        "elapsed_s": self.elapsed_s,
                        "eta_s": self.eta_s,
                        "turn_duration_s": self.last_turn_duration_s,
                        "progress_ratio": log.turn / max(1, req.turns),
                    },
                }

                arnheim_event = await arnheim_adapter.maybe_update(
                    turn=log.turn,
                    total_turns=req.turns,
                    phase=log.phase,
                    turn_log=log,
                    committed=committed,
                    coverage_ratio=self.coverage_ratio,
                    config=config,
                )
                if arnheim_event is not None:
                    self.arnheim_info = arnheim_adapter.info()
                    turn_data["arnheim"] = arnheim_event
                    await self.hub.broadcast({"type": "arnheim_update", "arnheim": arnheim_event})
                turn_logs.append(turn_data)
                await self.hub.broadcast({"type": "turn", "turn": turn_data})
                await asyncio.sleep(0)

                for feedback_event in feedback.pop_new_events():
                    self.feedback_info = feedback.info()
                    await self.hub.broadcast({"type": "feedback", "feedback": feedback_event})

            if req.stream_to_plotter and plotter is not None:
                await plotter.wait_for_queue_empty(timeout=240.0)

            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            session_dir = Path(req.output_root) / stamp
            gcode_path = session_dir / "painting.gcode"
            preview_path = session_dir / "preview.png"
            metadata_path = session_dir / "session.json"
            metrics_bundle_path = session_dir / "metrics_bundle.json"
            paths_bundle_path = session_dir / "paths_bundle.json"

            export_gcode(state.strokes, gcode_path, canvas_height_mm=req.height_mm, config=gcode_cfg)
            preview_written = render_preview(preview_path, state)
            self.feedback_info = feedback.info()
            stratum_stats = self._aggregate_stratum_stats(state.strokes)
            metrics_bundle_written = False
            paths_bundle_written = False
            if req.emit_metrics_bundle:
                metrics_bundle = build_metrics_bundle(
                    committed=state.strokes,
                    coverage_ratio=self.coverage_ratio,
                    config=config,
                    run_id=req.run_id,
                    parent_run_id=req.parent_run_id or None,
                    branch_id=req.branch_id or None,
                    style_pack=req.style_pack,
                    execution_mode=req.execution_mode,
                    chunk_index=req.chunk_index,
                    turn_count_completed=req.turns,
                    module_stats=self._frozen(self.module_stats),
                    source="live_monitor",
                    state=state,
                )
                metrics_bundle_path.parent.mkdir(parents=True, exist_ok=True)
                metrics_bundle_path.write_text(json.dumps(metrics_bundle, indent=2), encoding="utf-8")
                metrics_bundle_written = True
                paths_bundle = build_paths_bundle(
                    committed=state.strokes,
                    coverage_ratio=self.coverage_ratio,
                    config=config,
                    run_id=req.run_id,
                    parent_run_id=req.parent_run_id or None,
                    branch_id=req.branch_id or None,
                    style_pack=req.style_pack,
                    execution_mode=req.execution_mode,
                    chunk_index=req.chunk_index,
                    turn_count_completed=req.turns,
                    module_stats=self._frozen(self.module_stats),
                    source="live_monitor",
                    state=state,
                )
                paths_bundle_path.write_text(json.dumps(paths_bundle, indent=2), encoding="utf-8")
                paths_bundle_written = True

            metadata = {
                "history_version": 3,
                "timestamp": stamp,
                "request": asdict(req),
                "execution": {
                    "run_id": req.run_id,
                    "parent_run_id": req.parent_run_id or None,
                    "branch_id": req.branch_id or None,
                    "execution_mode": req.execution_mode,
                    "chunk_index": req.chunk_index,
                    "turn_range": {
                        "turn_start": resumed_turn_end + 1,
                        "turn_end": resumed_turn_end + req.turns,
                    },
                    "resume_supported": True,
                    "resume_from": req.resume_from or None,
                    "frozen_strata": list(req.freeze_strata or []),
                    "continued_from": resumed_from,
                },
                "summary": {
                    "stroke_count": len(state.strokes),
                    "coverage_ratio": self.coverage_ratio,
                    "streamed_to_plotter": req.stream_to_plotter,
                    "feedback_events": len(feedback.events),
                    "arnheim_events": len(arnheim_adapter.events),
                    "preview_written": preview_written,
                    "metrics_bundle_written": metrics_bundle_written,
                    "paths_bundle_written": paths_bundle_written,
                    "style_pack": req.style_pack,
                    "module_stats": self._frozen(self.module_stats),
                    "stratum_stats": stratum_stats,
                    "arnheim": self._frozen(self.arnheim_info),
                },
                "preview_path": str(preview_path) if preview_written else None,
                "metrics_bundle_path": str(metrics_bundle_path) if metrics_bundle_written else None,
                "paths_bundle_path": str(paths_bundle_path) if paths_bundle_written else None,
                "guidance": self._frozen(resolved_guidance),
                "guidance_applied": self._frozen(guidance_applied),
                "strokes": [serialize_stroke(stroke) for stroke in state.strokes],
                "rng": self._frozen(self.rng_info),
                "feedback": {
                    "config": feedback.info(),
                    "events": [
                        {
                            "turn": e.turn,
                            "mode": e.mode,
                            "applied": e.applied,
                            "source": e.source,
                            "frame_mean": e.frame_mean,
                            "frame_contrast": e.frame_contrast,
                            "attention_mean": e.attention_mean,
                            "note": e.note,
                        }
                        for e in feedback.events
                    ],
                },
                "turns": turn_logs,
                "arnheim_events": self._frozen(arnheim_adapter.events),
            }
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

            if req.execution_mode == "chunk-run":
                completed_summary = {
                    "protocol_version": "generator-chunk-result/v1",
                    "result_type": "generator_chunk_result",
                    "ok": True,
                    "run_id": req.run_id,
                    "parent_run_id": req.parent_run_id or None,
                    "branch_id": req.branch_id or None,
                    "history_version": 3,
                    "chunk_index": req.chunk_index,
                    "metrics_bundle_path": str(metrics_bundle_path) if metrics_bundle_written else None,
                    "paths_bundle_path": str(paths_bundle_path) if paths_bundle_written else None,
                    "turn_range": {
                        "turn_start": resumed_turn_end + 1,
                        "turn_end": resumed_turn_end + req.turns,
                    },
                    "summary": {
                        "stroke_count_delta": self.strokes_committed,
                        "coverage_ratio": self.coverage_ratio,
                        "turn_count_completed": req.turns,
                        "module_stats": self._frozen(self.module_stats),
                        "stratum_stats": stratum_stats,
                        "feedback_events": len(feedback.events),
                        "arnheim_events": len(arnheim_adapter.events),
                    },
                    "artifacts": {
                        "session_dir": str(session_dir),
                        "session_path": str(metadata_path),
                        "gcode_path": str(gcode_path),
                        "preview_path": str(preview_path) if preview_written else None,
                        "metrics_bundle_path": str(metrics_bundle_path) if metrics_bundle_written else None,
                        "paths_bundle_path": str(paths_bundle_path) if paths_bundle_written else None,
                        "metadata_path": str(metadata_path),
                    },
                    "next_state_ref": {
                        "resume_supported": True,
                        "session_path": str(metadata_path),
                    },
                    "guidance_applied": self._frozen(guidance_applied),
                    "continuation": {
                        "resume_from": req.resume_from or None,
                        "continued_from": resumed_from,
                        "frozen_strata": list(req.freeze_strata or []),
                    },
                    "arnheim": self._frozen(self.arnheim_info),
                    "rng_source": self.rng_info.get("active_source") or self.rng_info.get("type"),
                    "style_pack": req.style_pack,
                }
            else:
                completed_summary = {
                    "protocol_version": "generator-run-result/v1",
                    "result_type": "generator_run_result",
                    "ok": True,
                    "run_id": req.run_id,
                    "parent_run_id": req.parent_run_id or None,
                    "branch_id": req.branch_id or None,
                    "history_version": 3,
                    "execution_mode": req.execution_mode,
                    "chunk_index": req.chunk_index,
                    "metrics_bundle_path": str(metrics_bundle_path) if metrics_bundle_written else None,
                    "paths_bundle_path": str(paths_bundle_path) if paths_bundle_written else None,
                    "turn_range": {
                        "turn_start": resumed_turn_end + 1,
                        "turn_end": resumed_turn_end + req.turns,
                    },
                    "strokes_committed": self.strokes_committed,
                    "coverage_ratio": self.coverage_ratio,
                    "feedback_events": len(feedback.events),
                    "arnheim_events": len(arnheim_adapter.events),
                    "style_pack": req.style_pack,
                    "module_stats": self._frozen(self.module_stats),
                    "stratum_stats": stratum_stats,
                    "arnheim": self._frozen(self.arnheim_info),
                    "rng_source": self.rng_info.get("active_source") or self.rng_info.get("type"),
                    "session_dir": str(session_dir),
                    "gcode_path": str(gcode_path),
                    "preview_path": str(preview_path) if preview_written else None,
                    "metrics_bundle_path": str(metrics_bundle_path) if metrics_bundle_written else None,
                    "paths_bundle_path": str(paths_bundle_path) if paths_bundle_written else None,
                    "preview_written": preview_written,
                    "metadata_path": str(metadata_path),
                    "guidance_applied": self._frozen(guidance_applied),
                    "resume_supported": True,
                    "resume_from": req.resume_from or None,
                    "continued_from": resumed_from,
                    "frozen_strata": list(req.freeze_strata or []),
                }
            self.last_completed_summary = self._frozen(completed_summary)

            await self.hub.broadcast(
                {
                    "type": "run_completed",
                    "summary": self._frozen(completed_summary),
                }
            )

        except asyncio.CancelledError:
            await self.hub.broadcast({"type": "run_cancelled", "message": "Run cancelled"})
            raise

        except Exception as exc:
            self.last_error = str(exc)
            await self.hub.broadcast({"type": "run_error", "error": str(exc)})

        finally:
            if self._heartbeat_task is not None:
                self._heartbeat_task.cancel()
                try:
                    await self._heartbeat_task
                except asyncio.CancelledError:
                    pass
                self._heartbeat_task = None

            if plotter is not None:
                try:
                    if req.disable_remote_mode_on_finish:
                        await plotter.ensure_remote_mode(False)
                except Exception:
                    pass
                try:
                    await plotter.close()
                except Exception:
                    pass

            self._plotter_client = None
            self.running = False
            self.current_phase = "grow"
            self.total_turns = 0
            self.eta_s = None
            self.current_run_id = None
            self.current_parent_run_id = None
            self.current_branch_id = None
            self.current_execution_mode = "full-run"
            self.current_chunk_index = 0
            self.current_resume_from = None
            self.current_frozen_strata = []
            self.current_guidance = None
            self.current_stratum_stats = {}
            await self.hub.broadcast({"type": "idle", "snapshot": self.snapshot()})

    async def _on_plotter_message(self, message: dict[str, Any]) -> None:
        mtype = message.get("type")
        if mtype == "status":
            self.plotter_status = {
                "remote_mode": bool(message.get("remote_mode")),
                "online": bool(message.get("online")),
                "grbl_state": str(message.get("grbl_state", "Unknown")),
                "external_queue_size": int(message.get("external_queue_size", 0)),
                "position": message.get("position", {}),
                "last_io": message.get("last_io", {}),
                "heightmap": message.get("heightmap", {}),
            }
            await self.hub.broadcast({"type": "plotter_status", "status": self.plotter_status})
            return

        if mtype in {
            "external_progress",
            "external_error",
            "external_command_rejected",
            "remote_mode_changed",
            "external_stream_started",
            "external_stream_stopped",
            "error",
        }:
            await self.hub.broadcast({"type": "plotter_event", "event": message})

    def _serialize_stroke(self, stroke: Stroke, preview_spacing_mm: float) -> dict[str, Any]:
        preview_points = decimate_polyline(stroke.points, preview_spacing_mm)
        return {
            "points": [[round(p[0], 3), round(p[1], 3)] for p in preview_points],
            "width_mm": round(stroke.width_mm, 3),
            "intensity": round(stroke.intensity, 4),
            "agent_name": stroke.agent_name,
            "stratum": stroke.stratum,
            "faction": stroke.faction,
            "turn": stroke.turn,
            "score": round(stroke.score, 6),
        }


HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Morphogenic Live Monitor</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

    :root {
      --bg: #efe9de;
      --panel: #f7f3eb;
      --ink: #1f1c18;
      --muted: #6d6256;
      --order: #245a99;
      --chaos: #b03322;
      --neutral: #2c2c2c;
      --accent: #c17f2f;
      --line: #d8cfbf;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      color: var(--ink);
      background:
        radial-gradient(circle at 10% 0%, #fdf9f1 0%, rgba(253,249,241,0) 42%),
        radial-gradient(circle at 90% 100%, #e9ddd0 0%, rgba(233,221,208,0) 40%),
        var(--bg);
      font-family: 'Space Grotesk', sans-serif;
    }

    .wrap {
      max-width: 1280px;
      margin: 0 auto;
      padding: 18px;
      display: grid;
      grid-template-columns: 370px 1fr;
      gap: 14px;
    }

    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 14px;
      box-shadow: 0 10px 26px rgba(40, 28, 12, 0.07);
    }

    .left {
      padding: 14px;
      display: grid;
      gap: 12px;
      align-content: start;
      max-height: calc(100vh - 36px);
      overflow: auto;
    }

    h1 {
      margin: 0;
      font-size: 1.2rem;
      letter-spacing: .02em;
    }

    .sub {
      color: var(--muted);
      font-size: .9rem;
      margin-top: 2px;
    }

    .group {
      border-top: 1px solid var(--line);
      padding-top: 10px;
      display: grid;
      gap: 8px;
    }

    .group h2 {
      margin: 0;
      font-size: .82rem;
      text-transform: uppercase;
      letter-spacing: .08em;
      color: var(--muted);
    }

    label {
      display: grid;
      gap: 4px;
      font-size: .83rem;
    }

    input, select, button {
      font: inherit;
    }

    input, select {
      background: #fff;
      border: 1px solid #c9bca7;
      border-radius: 9px;
      padding: 7px 9px;
      color: var(--ink);
      width: 100%;
    }

    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }

    .checks {
      display: grid;
      gap: 7px;
      font-size: .85rem;
      color: var(--ink);
    }

    .checks label {
      grid-template-columns: auto 1fr;
      align-items: center;
      gap: 8px;
    }

    button {
      border: none;
      border-radius: 999px;
      padding: 9px 13px;
      font-weight: 700;
      cursor: pointer;
      transition: transform .08s ease;
    }

    button:active { transform: translateY(1px); }

    .btn-start {
      background: linear-gradient(90deg, #d07d2d, #d89a4d);
      color: #fff;
    }

    .btn-stop {
      background: #24211c;
      color: #fff;
    }

    .btn-clear {
      background: #ece4d8;
      color: #3c342a;
      border: 1px solid #cdbfa9;
    }

    .btn-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }

    .btn-row-3 {
      grid-template-columns: 1fr 1fr 1fr;
    }

    .inline-check {
      grid-template-columns: auto 1fr;
      align-items: center;
      gap: 8px;
      font-size: .82rem;
      color: var(--muted);
    }

    .inline-check input {
      width: auto;
      margin: 0;
    }

    .status {
      font-family: 'IBM Plex Mono', monospace;
      font-size: .78rem;
      line-height: 1.4;
      white-space: pre-wrap;
      background: #fff;
      border: 1px solid var(--line);
      border-radius: 9px;
      padding: 8px;
      min-height: 130px;
      max-height: 190px;
      overflow: auto;
    }

    .stage {
      padding: 10px;
      display: grid;
      gap: 10px;
      align-content: start;
    }

    .hud {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      font-size: .8rem;
      color: var(--muted);
    }

    .chip {
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 5px 9px;
      background: #fff;
    }

    .chip.stale {
      border-color: #c45a42;
      color: #8f2f1f;
      background: #fff2ed;
    }

    .chip.live {
      border-color: #5a9b6d;
      color: #2e6c42;
      background: #effaf2;
    }

    .canvas-wrap {
      border: 1px solid var(--line);
      border-radius: 12px;
      background: #f7f5ef;
      aspect-ratio: 1 / 1;
      width: min(100%, calc(100vh - 140px));
      max-width: 100%;
      overflow: hidden;
      justify-self: center;
      position: relative;
    }

    canvas {
      width: 100%;
      height: 100%;
      display: block;
    }

    .legend {
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      align-items: center;
      font-size: .78rem;
      color: var(--muted);
    }

    .legend-toggle {
      margin-left: auto;
    }

    .legend .dot {
      width: 10px;
      height: 10px;
      display: inline-block;
      border-radius: 50%;
      margin-right: 5px;
    }

    @media (max-width: 980px) {
      .wrap {
        grid-template-columns: 1fr;
      }

      .left {
        max-height: none;
      }

      .canvas-wrap {
        width: 100%;
        aspect-ratio: 1 / 1;
      }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <section class="panel left">
      <div>
        <h1>Morphogenic Live Monitor</h1>
        <div class="sub">Turn-based growth + optional GRBL remote streaming</div>
      </div>

      <div class="group">
        <h2>Actions</h2>
        <div class="btn-row btn-row-3">
          <button class="btn-start" id="start-btn-top">Start Run</button>
          <button class="btn-stop" id="stop-btn-top">Stop</button>
          <button class="btn-clear" id="clear-btn-top">Clear</button>
        </div>
        <label class="inline-check"><input id="clear-before-start" type="checkbox" checked />Clear canvas before start</label>
        <div class="sub" id="actions-note">Idle until you press Start Run.</div>
      </div>

      <div class="group">
        <h2>Run</h2>
        <div class="row">
          <label>Width (mm)<input id="width" type="number" value="2500" /></label>
          <label>Height (mm)<input id="height" type="number" value="2500" /></label>
        </div>
        <div class="row">
          <label>Turns<input id="turns" type="number" value="140" /></label>
          <label>Seed<input id="seed" type="number" value="42" /></label>
        </div>
        <div class="row">
          <label>Mode
            <select id="mode">
              <option value="adversarial" selected>adversarial</option>
              <option value="collaborative">collaborative</option>
            </select>
          </label>
          <label>Order/Chaos Bias<input id="bias" type="number" min="0" max="1" step="0.01" value="0.52" /></label>
        </div>
        <label>Style Pack
          <select id="style-pack">
            <option value="triad-v1" selected>triad-v1 (venation + rd + attractor)</option>
            <option value="network-v1">network-v1 (differential + physarum + attractor)</option>
            <option value="hybrid-v1">hybrid-v1 (venation + differential + rd + physarum + attractor + disruptor)</option>
            <option value="territorial-v1">territorial-v1 (hybrid ecology + Voronoi/Lloyd zoning)</option>
            <option value="scalar-v1">scalar-v1 (territorial scalar contours + network scaffold)</option>
            <option value="accretion-v1">accretion-v1 (eden massing + dla branching + territorial contours)</option>
            <option value="phyllotaxis-v1">phyllotaxis-v1 (motif anchors + venation + territorial contours)</option>
            <option value="advection-v1">advection-v1 (flow-field advection + scalar contours + territorial routing)</option>
            <option value="transitions-v1">transitions-v1 (excitable transition fronts + advection + territorial contours)</option>
            <option value="classic">classic (structure + gesture + disruptor)</option>
          </select>
        </label>
        <div class="row">
          <label>Proposals/agent<input id="proposals" type="number" value="7" /></label>
          <label>Commits/turn<input id="commits" type="number" value="2" /></label>
        </div>
      </div>

      <div class="group">
        <h2>Continuation</h2>
        <label>Resume From Session<input id="resume-from" value="" placeholder="output/.../session.json" /></label>
        <div class="row">
          <label>Branch ID<input id="branch-id" value="" placeholder="auto from resumed run" /></label>
          <label>Parent Run ID<input id="parent-run-id" value="" placeholder="optional override" /></label>
        </div>
        <div class="row">
          <label>Chunk Index<input id="chunk-index" type="number" value="0" min="0" /></label>
          <label>Freeze Strata<input id="freeze-strata" value="" placeholder="scaffold,form" /></label>
        </div>
      </div>

      <div class="group">
        <h2>Plotter</h2>
        <label>Plotter WS URL<input id="plotter-url" value="ws://127.0.0.1:8000/ws" /></label>
        <div class="row">
          <label>Travel F<input id="travel-rate" type="number" value="2400" /></label>
          <label>Paint F<input id="paint-rate" type="number" value="1200" /></label>
        </div>
        <div class="row">
          <label>Queue High-Water<input id="queue-water" type="number" value="120" /></label>
          <label>Point Spacing<input id="point-spacing" type="number" step="0.1" value="0.6" /></label>
        </div>
        <div class="checks">
          <label><input id="stream-enabled" type="checkbox" />Stream to plotter</label>
          <label><input id="invert-y" type="checkbox" checked />Invert Y for machine coords</label>
          <label><input id="disable-remote-on-finish" type="checkbox" checked />Disable remote mode on finish</label>
        </div>
      </div>

      <div class="group">
        <h2>Randomness</h2>
        <label>RNG Source
          <select id="rng-source">
            <option value="local" selected>local</option>
            <option value="entropy-auto">entropy-auto</option>
            <option value="entropy-only">entropy-only</option>
          </select>
        </label>
        <label>Entropy /latest URL<input id="entropy-url" value="http://192.168.1.194:8080/latest" /></label>
        <div class="row">
          <label>Timeout (s)<input id="entropy-timeout" type="number" step="0.1" value="0.8" /></label>
          <label>Refresh draws<input id="entropy-refresh" type="number" value="96" /></label>
        </div>
      </div>

      <div class="group">
        <h2>Feedback</h2>
        <label>Feedback mode
          <select id="feedback-mode">
            <option value="none" selected>none</option>
            <option value="directory">directory</option>
          </select>
        </label>
        <label>Frame directory<input id="feedback-dir" value="feedback_frames" /></label>
        <div class="row">
          <label>Every turns<input id="feedback-every" type="number" value="8" /></label>
          <label>Blend strength<input id="feedback-strength" type="number" min="0" max="1" step="0.01" value="0.22" /></label>
        </div>
      </div>

      <div class="group">
        <h2>Arnheim Adapter</h2>
        <label>Mode
          <select id="arnheim-mode">
            <option value="off" selected>off</option>
            <option value="observe">observe (suggest only)</option>
            <option value="assist">assist (apply controls)</option>
          </select>
        </label>
        <label>Critic Core URL<input id="arnheim-url" value="http://127.0.0.1:8010" /></label>
        <label>Intent<input id="arnheim-intent" value="" placeholder="calm, balanced, energetic" /></label>
        <div class="row">
          <label>Every turns<input id="arnheim-every" type="number" value="12" /></label>
          <label>Max edits<input id="arnheim-max-edits" type="number" value="3" min="1" max="10" /></label>
        </div>
        <label>Timeout (s)<input id="arnheim-timeout" type="number" min="0.2" max="5" step="0.1" value="1.5" /></label>
      </div>

      <div class="btn-row btn-row-3">
        <button class="btn-start" id="start-btn">Start Run</button>
        <button class="btn-stop" id="stop-btn">Stop</button>
        <button class="btn-clear" id="clear-btn">Clear</button>
      </div>

      <div class="group">
        <h2>Runtime</h2>
        <div id="runtime" class="status"></div>
      </div>

      <div class="group">
        <h2>Modules</h2>
        <div id="modules" class="status"></div>
      </div>

      <div class="group">
        <h2>Guidance</h2>
        <div id="guidance" class="status"></div>
      </div>

      <div class="group">
        <h2>Strata</h2>
        <div id="strata" class="status"></div>
      </div>

      <div class="group">
        <h2>Territories</h2>
        <div id="territories" class="status"></div>
      </div>

      <div class="group">
        <h2>Status</h2>
        <div id="status" class="status"></div>
      </div>

      <div class="group">
        <h2>Plotter</h2>
        <div id="plotter" class="status"></div>
      </div>
    </section>

    <section class="panel stage">
      <div class="hud" id="hud">
        <span class="chip" id="hud-run">idle</span>
        <span class="chip" id="hud-turn">turn: 0</span>
        <span class="chip" id="hud-strokes">strokes: 0</span>
        <span class="chip" id="hud-coverage">coverage: 0.0000</span>
        <span class="chip" id="hud-phase">phase: -</span>
        <span class="chip" id="hud-elapsed">elapsed: 0.0s</span>
        <span class="chip" id="hud-eta">eta: -</span>
        <span class="chip" id="hud-events">events: 0</span>
      </div>
      <div class="legend">
        <span><span class="dot" style="background:#245a99"></span>order</span>
        <span><span class="dot" style="background:#b03322"></span>chaos</span>
        <span><span class="dot" style="background:#2c2c2c"></span>neutral</span>
        <label class="inline-check legend-toggle"><input id="show-zones" type="checkbox" checked />show zones</label>
      </div>
      <div class="canvas-wrap">
        <canvas id="canvas"></canvas>
      </div>
    </section>
  </div>

  <script>
    const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ui/ws`);
    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d');

    let canvasMm = { width: 2500, height: 2500 };
    let runState = 'idle';
    let strokeBuffer = [];
    let moduleNames = [];
    let moduleStats = { proposed: {}, committed: {}, last_turn: {} };
    let guidanceInfo = null;
    let stratumStats = {};
    let territoryInfo = [];
    let continuationInfo = { resume_from: null, frozen_strata: [], branch_id: null, parent_run_id: null, chunk_index: 0 };
    let runtimeInfo = {
      running: false,
      current_turn: 0,
      total_turns: 0,
      phase: '-',
      elapsed_s: 0,
      eta_s: null,
      turn_duration_s: null,
      strokes_committed: 0,
      coverage_ratio: 0,
    };
    let eventCount = 0;
    let heartbeatCount = 0;
    let lastMessageAt = Date.now();
    let lastMessageType = '-';
    let lastSnapshotRequestAt = 0;
    let wsConnected = false;

    function numberOr(value, fallback = 0) {
      const n = Number(value);
      return Number.isFinite(n) ? n : fallback;
    }

    function normalizeCanvasDims(raw) {
      const width = Number(raw && (raw.width ?? raw.width_mm));
      const height = Number(raw && (raw.height ?? raw.height_mm));
      return {
        width: Number.isFinite(width) && width > 0 ? width : canvasMm.width,
        height: Number.isFinite(height) && height > 0 ? height : canvasMm.height,
      };
    }

    function normalizeModuleStats(raw) {
      if (!raw || typeof raw !== 'object') {
        return { proposed: {}, committed: {}, last_turn: {} };
      }
      return {
        proposed: raw.proposed || {},
        committed: raw.committed || {},
        last_turn: raw.last_turn || {},
      };
    }

    function normalizeTerritories(raw) {
      if (!Array.isArray(raw)) return [];
      return raw
        .filter((row) => row && typeof row === 'object')
        .map((row) => ({
          zone_id: String(row.zone_id || ''),
          role: String(row.role || ''),
          x_mm: numberOr(row.x_mm, 0),
          y_mm: numberOr(row.y_mm, 0),
          width_mm: numberOr(row.width_mm, 0),
          height_mm: numberOr(row.height_mm, 0),
          permeability: numberOr(row.permeability, 0),
          coverage: numberOr(row.coverage, NaN),
        }));
    }

    function fitCanvas() {
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, Math.floor(rect.width));
      canvas.height = Math.max(1, Math.floor(rect.height));
      redrawAll();
    }

    function clearCanvas() {
      ctx.fillStyle = '#f6f2ea';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    }

    function territoryPalette(role) {
      const palettes = {
        anchor: { fill: 'rgba(36,90,153,0.08)', stroke: 'rgba(36,90,153,0.38)', text: '#245a99' },
        counterweight: { fill: 'rgba(176,126,42,0.08)', stroke: 'rgba(176,126,42,0.40)', text: '#8a6422' },
        form: { fill: 'rgba(76,117,73,0.08)', stroke: 'rgba(76,117,73,0.40)', text: '#3f6540' },
        field: { fill: 'rgba(69,128,118,0.07)', stroke: 'rgba(69,128,118,0.34)', text: '#376c66' },
        reserve: { fill: 'rgba(120,116,104,0.05)', stroke: 'rgba(120,116,104,0.26)', text: '#6f6a5e' },
        tension: { fill: 'rgba(176,51,34,0.07)', stroke: 'rgba(176,51,34,0.34)', text: '#9b3a2b' },
        conduit: { fill: 'rgba(108,78,132,0.07)', stroke: 'rgba(108,78,132,0.34)', text: '#664b7f' },
      };
      return palettes[role] || { fill: 'rgba(44,44,44,0.05)', stroke: 'rgba(44,44,44,0.24)', text: '#383838' };
    }

    function drawTerritories({ labels = false } = {}) {
      const zoneToggle = document.getElementById('show-zones');
      if (!zoneToggle || !zoneToggle.checked) return;
      if (!territoryInfo || territoryInfo.length === 0) return;

      territoryInfo.forEach((zone) => {
        const [x0, y0] = mmToPx([zone.x_mm, zone.y_mm]);
        const [x1, y1] = mmToPx([zone.x_mm + zone.width_mm, zone.y_mm + zone.height_mm]);
        const x = Math.min(x0, x1);
        const y = Math.min(y0, y1);
        const w = Math.max(1, Math.abs(x1 - x0));
        const h = Math.max(1, Math.abs(y1 - y0));
        const palette = territoryPalette(zone.role);

        if (!labels) {
          ctx.save();
          ctx.fillStyle = palette.fill;
          ctx.strokeStyle = palette.stroke;
          ctx.lineWidth = 1;
          ctx.setLineDash([7, 5]);
          ctx.fillRect(x, y, w, h);
          ctx.strokeRect(x, y, w, h);
          ctx.restore();
          return;
        }

        if (w < 54 || h < 22) return;
        const coverage = Number.isFinite(zone.coverage) ? ` c${zone.coverage.toFixed(3)}` : '';
        const label = `${zone.role || 'zone'}${coverage}`;
        ctx.save();
        ctx.font = '600 11px IBM Plex Mono, monospace';
        const labelW = ctx.measureText(label).width + 10;
        if (labelW < w - 6) {
          ctx.fillStyle = 'rgba(255,255,255,0.82)';
          ctx.fillRect(x + 4, y + 4, labelW, 16);
          ctx.fillStyle = palette.text;
          ctx.fillText(label, x + 8, y + 15);
        }
        ctx.restore();
      });
    }

    function redrawAll() {
      clearCanvas();
      drawTerritories();
      if (strokeBuffer.length === 0) {
        ctx.fillStyle = 'rgba(31,28,24,0.45)';
        ctx.font = '600 16px Space Grotesk, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('No strokes yet. Press Start Run.', canvas.width * 0.5, canvas.height * 0.5);
      }
      strokeBuffer.forEach(drawStroke);
      drawTerritories({ labels: true });
    }

    function mmToPx(pt) {
      const sx = canvas.width / Math.max(1, canvasMm.width);
      const sy = canvas.height / Math.max(1, canvasMm.height);
      return [pt[0] * sx, pt[1] * sy];
    }

    function factionColor(faction) {
      if (faction === 'order') return 'rgba(36,90,153,0.42)';
      if (faction === 'chaos') return 'rgba(176,51,34,0.40)';
      return 'rgba(44,44,44,0.34)';
    }

    function drawStroke(stroke) {
      const points = stroke.points || [];
      if (points.length < 2) return;

      ctx.strokeStyle = factionColor(stroke.faction);
      const lineScale = canvas.width / Math.max(1, canvasMm.width);
      ctx.lineWidth = Math.max(1, numberOr(stroke.width_mm, 1.0) * lineScale);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';

      ctx.beginPath();
      const p0 = mmToPx(points[0]);
      ctx.moveTo(p0[0], p0[1]);
      for (let i = 1; i < points.length; i++) {
        const p = mmToPx(points[i]);
        ctx.lineTo(p[0], p[1]);
      }
      ctx.stroke();
    }

    function formatSeconds(v) {
      const n = Number(v);
      if (!Number.isFinite(n) || n < 0) return '-';
      if (n < 60) return `${n.toFixed(1)}s`;
      const m = Math.floor(n / 60);
      const s = Math.floor(n % 60);
      return `${m}m ${String(s).padStart(2, '0')}s`;
    }

    function formatCounts(counts) {
      if (!counts || typeof counts !== 'object') return '-';
      const items = Object.entries(counts)
        .map(([k, v]) => [k, Number(v) || 0])
        .sort((a, b) => b[1] - a[1]);
      if (items.length === 0) return '-';
      return items.map(([k, v]) => `${k}:${v}`).join(', ');
    }

    function setStatus(text) {
      document.getElementById('status').textContent = text;
    }

    function setRuntime(text) {
      document.getElementById('runtime').textContent = text;
    }

    function setModules(text) {
      document.getElementById('modules').textContent = text;
    }

    function setGuidance(text) {
      document.getElementById('guidance').textContent = text;
    }

    function setStrata(text) {
      document.getElementById('strata').textContent = text;
    }

    function setTerritoriesPanel(text) {
      document.getElementById('territories').textContent = text;
    }

    function setPlotter(text) {
      document.getElementById('plotter').textContent = text;
    }

    function setActionsNote(text) {
      document.getElementById('actions-note').textContent = text;
    }

    function touchActivity(messageType) {
      eventCount += 1;
      lastMessageAt = Date.now();
      lastMessageType = messageType || '-';
    }

    function updateActivityChip() {
      const chip = document.getElementById('hud-events');
      const ageS = (Date.now() - lastMessageAt) / 1000;
      chip.textContent = `events: ${eventCount} | age: ${ageS.toFixed(1)}s`;
      const stale = runState === 'running' && ageS > 2.0;
      chip.classList.toggle('stale', stale);
      chip.classList.toggle('live', !stale);
    }

    function updateHud(snapshot) {
      const running = Boolean(snapshot.running);
      const runChip = document.getElementById('hud-run');
      runChip.textContent = running ? 'running' : 'idle';
      runChip.classList.toggle('live', running);
      runChip.classList.toggle('stale', false);

      document.getElementById('hud-turn').textContent = `turn: ${snapshot.current_turn ?? runtimeInfo.current_turn ?? 0}`;
      document.getElementById('hud-strokes').textContent = `strokes: ${snapshot.strokes_committed ?? runtimeInfo.strokes_committed ?? 0}`;

      const coverage = numberOr(snapshot.coverage_ratio ?? runtimeInfo.coverage_ratio, 0);
      document.getElementById('hud-coverage').textContent = `coverage: ${coverage.toFixed(4)}`;

      const phase = snapshot.current_phase || snapshot.phase || runtimeInfo.phase || '-';
      document.getElementById('hud-phase').textContent = `phase: ${phase}`;
      document.getElementById('hud-elapsed').textContent = `elapsed: ${formatSeconds(snapshot.elapsed_s ?? runtimeInfo.elapsed_s)}`;
      document.getElementById('hud-eta').textContent = `eta: ${formatSeconds(snapshot.eta_s ?? runtimeInfo.eta_s)}`;
    }

    function renderRuntimePanel() {
      const ageS = (Date.now() - lastMessageAt) / 1000;
      const lines = [
        `ws: ${wsConnected ? 'connected' : 'disconnected'}`,
        `run: ${runState}`,
        `turn: ${runtimeInfo.current_turn || 0}/${runtimeInfo.total_turns || '-'}`,
        `phase: ${runtimeInfo.phase || '-'}`,
        `elapsed: ${formatSeconds(runtimeInfo.elapsed_s)}`,
        `eta: ${formatSeconds(runtimeInfo.eta_s)}`,
        `last_turn: ${formatSeconds(runtimeInfo.turn_duration_s)}`,
        `strokes: ${runtimeInfo.strokes_committed || 0}`,
        `messages: ${eventCount}`,
        `heartbeats: ${heartbeatCount}`,
        `last_msg: ${lastMessageType} (${ageS.toFixed(1)}s ago)`,
      ];
      setRuntime(lines.join('\\n'));
    }

    function renderModulesPanel() {
      const lastTurn = moduleStats.last_turn || {};
      const lines = [
        `loaded: ${moduleNames.length > 0 ? moduleNames.join(', ') : '-'}`,
        `last_turn: ${lastTurn.turn ?? '-'}`,
        `last_phase: ${lastTurn.phase ?? '-'}`,
        `proposals(turn): ${formatCounts(lastTurn.proposals_by_agent)}`,
        `commits(turn): ${formatCounts(lastTurn.committed_by_agent)}`,
        `proposals(total): ${formatCounts(moduleStats.proposed)}`,
        `commits(total): ${formatCounts(moduleStats.committed)}`,
      ];
      setModules(lines.join('\\n'));
    }

    function renderGuidancePanel() {
      const applied = guidanceInfo && guidanceInfo.applied ? guidanceInfo.applied : {};
      const lines = [
        `resume_from: ${continuationInfo.resume_from || '-'}`,
        `branch_id: ${continuationInfo.branch_id || '-'}`,
        `parent_run_id: ${continuationInfo.parent_run_id || '-'}`,
        `chunk_index: ${continuationInfo.chunk_index ?? 0}`,
        `frozen_strata: ${(continuationInfo.frozen_strata || []).join(', ') || '-'}`,
        `guidance_id: ${(guidanceInfo && guidanceInfo.guidance_id) ? guidanceInfo.guidance_id : '-'}`,
        `stage_id: ${(guidanceInfo && guidanceInfo.stage_id) ? guidanceInfo.stage_id : '-'}`,
        `intent: ${(guidanceInfo && guidanceInfo.intent) ? guidanceInfo.intent : '-'}`,
        `controls: ${formatCounts(applied.control_targets)}`,
        `phase_biases: ${formatCounts(applied.phase_biases)}`,
        `regional_directives: ${applied.regional_directive_count ?? 0}`,
        `actions: ${(applied.actions || []).map((a) => a.action_id).join(', ') || '-'}`,
      ];
      setGuidance(lines.join('\\n'));
    }

    function renderStrataPanel() {
      const lines = [
        `committed(total): ${formatCounts(stratumStats)}`,
        `frozen: ${(continuationInfo.frozen_strata || []).join(', ') || '-'}`,
      ];
      setStrata(lines.join('\\n'));
    }

    function renderTerritoriesPanel() {
      const toggle = document.getElementById('show-zones');
      if (!territoryInfo || territoryInfo.length === 0) {
        setTerritoriesPanel('zones: -\\noverlay: none');
        return;
      }
      const lines = [
        `zones: ${territoryInfo.length}`,
        `overlay: ${toggle && toggle.checked ? 'visible' : 'hidden'}`,
      ];
      territoryInfo
        .slice()
        .sort((a, b) => String(a.role).localeCompare(String(b.role)) || String(a.zone_id).localeCompare(String(b.zone_id)))
        .forEach((zone) => {
          const coverage = Number.isFinite(zone.coverage) ? zone.coverage.toFixed(3) : '-';
          lines.push(`${zone.zone_id || '-'} ${zone.role || '-'} cov:${coverage} perm:${numberOr(zone.permeability, 0).toFixed(2)}`);
        });
      setTerritoriesPanel(lines.join('\\n'));
    }

    function applySnapshot(msg) {
      runState = msg.running ? 'running' : 'idle';
      canvasMm = normalizeCanvasDims(msg.canvas);
      strokeBuffer = msg.strokes || [];
      moduleNames = msg.module_names || moduleNames;
      moduleStats = normalizeModuleStats(msg.module_stats);
      guidanceInfo = msg.guidance || guidanceInfo;
      stratumStats = msg.stratum_stats || stratumStats;
      territoryInfo = normalizeTerritories(msg.territories || territoryInfo);
      continuationInfo = {
        resume_from: msg.resume_from || continuationInfo.resume_from,
        frozen_strata: msg.frozen_strata || continuationInfo.frozen_strata,
        branch_id: msg.branch_id || continuationInfo.branch_id,
        parent_run_id: msg.parent_run_id || continuationInfo.parent_run_id,
        chunk_index: numberOr(msg.chunk_index, continuationInfo.chunk_index),
      };
      runtimeInfo = {
        running: Boolean(msg.running),
        current_turn: numberOr(msg.current_turn, runtimeInfo.current_turn),
        total_turns: numberOr(msg.total_turns, runtimeInfo.total_turns),
        phase: msg.current_phase || runtimeInfo.phase,
        elapsed_s: numberOr(msg.elapsed_s, runtimeInfo.elapsed_s),
        eta_s: msg.eta_s,
        turn_duration_s: msg.last_turn_duration_s,
        strokes_committed: numberOr(msg.strokes_committed, runtimeInfo.strokes_committed),
        coverage_ratio: numberOr(msg.coverage_ratio, runtimeInfo.coverage_ratio),
      };
      fitCanvas();
      updateHud(msg);
      renderRuntimePanel();
      renderModulesPanel();
      renderGuidancePanel();
      renderStrataPanel();
      renderTerritoriesPanel();
    }

    function requestSnapshot() {
      if (ws.readyState !== WebSocket.OPEN) return;
      ws.send(JSON.stringify({ type: 'get_snapshot' }));
      lastSnapshotRequestAt = Date.now();
    }

    function requestStart() {
      if (ws.readyState !== WebSocket.OPEN) {
        setStatus('monitor not connected');
        return;
      }

      const payload = {
        type: 'start_run',
        request: {
          width_mm: Number(document.getElementById('width').value),
          height_mm: Number(document.getElementById('height').value),
          turns: Number(document.getElementById('turns').value),
          seed: Number(document.getElementById('seed').value),
          mode: document.getElementById('mode').value,
          order_chaos_bias: Number(document.getElementById('bias').value),
          style_pack: document.getElementById('style-pack').value,
          proposals_per_agent: Number(document.getElementById('proposals').value),
          commits_per_turn: Number(document.getElementById('commits').value),

          stream_to_plotter: document.getElementById('stream-enabled').checked,
          plotter_ws_url: document.getElementById('plotter-url').value,
          travel_rate_mm_min: Number(document.getElementById('travel-rate').value),
          paint_rate_mm_min: Number(document.getElementById('paint-rate').value),
          queue_high_water: Number(document.getElementById('queue-water').value),
          min_point_spacing_mm: Number(document.getElementById('point-spacing').value),
          invert_y: document.getElementById('invert-y').checked,
          disable_remote_mode_on_finish: document.getElementById('disable-remote-on-finish').checked,

          rng_source: document.getElementById('rng-source').value,
          entropy_latest_url: document.getElementById('entropy-url').value,
          entropy_timeout_s: Number(document.getElementById('entropy-timeout').value),
          entropy_refresh_draws: Number(document.getElementById('entropy-refresh').value),

          feedback_mode: document.getElementById('feedback-mode').value,
          feedback_directory: document.getElementById('feedback-dir').value,
          feedback_every_turns: Number(document.getElementById('feedback-every').value),
          feedback_blend_strength: Number(document.getElementById('feedback-strength').value),

          arnheim_mode: document.getElementById('arnheim-mode').value,
          arnheim_base_url: document.getElementById('arnheim-url').value,
          arnheim_intent: document.getElementById('arnheim-intent').value,
          arnheim_every_turns: Number(document.getElementById('arnheim-every').value),
          arnheim_max_edits: Number(document.getElementById('arnheim-max-edits').value),
          arnheim_timeout_s: Number(document.getElementById('arnheim-timeout').value),
          parent_run_id: document.getElementById('parent-run-id').value,
          branch_id: document.getElementById('branch-id').value,
          chunk_index: Number(document.getElementById('chunk-index').value),
          resume_from: document.getElementById('resume-from').value,
          freeze_strata: document.getElementById('freeze-strata').value,
        },
      };

      const clearFirst = document.getElementById('clear-before-start').checked;
      setActionsNote(clearFirst ? 'Clearing previous state and starting run...' : 'Starting run...');
      if (clearFirst && runState !== 'running') {
        ws.send(JSON.stringify({ type: 'clear_state' }));
        setTimeout(() => ws.send(JSON.stringify(payload)), 70);
      } else {
        ws.send(JSON.stringify(payload));
      }
    }

    function requestStop() {
      if (ws.readyState !== WebSocket.OPEN) return;
      ws.send(JSON.stringify({ type: 'stop_run' }));
      setActionsNote('Stop requested...');
    }

    function requestClear() {
      if (ws.readyState !== WebSocket.OPEN) return;
      ws.send(JSON.stringify({ type: 'clear_state' }));
      setActionsNote('Clear requested...');
    }

    ws.onopen = () => {
      wsConnected = true;
      requestSnapshot();
      setStatus('monitor connected\\nidle until Start Run');
      setActionsNote('Connected.');
      renderRuntimePanel();
      renderGuidancePanel();
      renderStrataPanel();
      renderTerritoriesPanel();
    };

    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      touchActivity(msg.type);

      if (msg.type === 'snapshot') {
        applySnapshot(msg);
        const s = [
          `run: ${msg.running ? 'running' : 'idle'}`,
          `turn: ${msg.current_turn ?? 0}`,
          `phase: ${msg.current_phase || '-'}`,
          `strokes: ${msg.strokes_committed ?? 0}`,
          `coverage: ${Number(msg.coverage_ratio ?? 0).toFixed(4)}`,
          `style_pack: ${msg.style_pack || '-'}`,
          `rng: ${(msg.rng && (msg.rng.mode || msg.rng.type)) ? (msg.rng.mode || msg.rng.type) : '-'}`,
          `feedback: ${(msg.feedback && msg.feedback.mode) ? msg.feedback.mode : '-'}`,
          `error: ${msg.last_error || '-'}`,
        ].join('\\n');
        setStatus(s);
        return;
      }

      if (msg.type === 'heartbeat') {
        heartbeatCount += 1;
        const rt = msg.runtime || {};
        runtimeInfo.running = Boolean(rt.running ?? runtimeInfo.running);
        runtimeInfo.current_turn = numberOr(rt.current_turn, runtimeInfo.current_turn);
        runtimeInfo.total_turns = numberOr(rt.total_turns, runtimeInfo.total_turns);
        runtimeInfo.phase = rt.phase || runtimeInfo.phase;
        runtimeInfo.elapsed_s = numberOr(rt.elapsed_s, runtimeInfo.elapsed_s);
        runtimeInfo.eta_s = rt.eta_s ?? runtimeInfo.eta_s;
        runtimeInfo.turn_duration_s = rt.last_turn_duration_s ?? runtimeInfo.turn_duration_s;
        runtimeInfo.strokes_committed = numberOr(rt.strokes_committed, runtimeInfo.strokes_committed);
        runtimeInfo.coverage_ratio = numberOr(rt.coverage_ratio, runtimeInfo.coverage_ratio);
        runState = runtimeInfo.running ? 'running' : runState;
        updateHud({
          running: runtimeInfo.running,
          current_turn: runtimeInfo.current_turn,
          current_phase: runtimeInfo.phase,
          strokes_committed: runtimeInfo.strokes_committed,
          coverage_ratio: runtimeInfo.coverage_ratio,
          elapsed_s: runtimeInfo.elapsed_s,
          eta_s: runtimeInfo.eta_s,
        });
        renderRuntimePanel();
        return;
      }

      if (msg.type === 'run_started') {
        canvasMm = normalizeCanvasDims(msg.canvas);
        runState = 'running';
        const continuedFrom = (msg.execution && msg.execution.continued_from) ? msg.execution.continued_from : null;
        runtimeInfo.current_turn = continuedFrom ? numberOr(continuedFrom.restored_turn_end, 0) : 0;
        runtimeInfo.total_turns = msg.execution && msg.execution.turn_range
          ? numberOr(msg.execution.turn_range.turn_end, runtimeInfo.total_turns)
          : runtimeInfo.total_turns;
        runtimeInfo.phase = continuedFrom ? runtimeInfo.phase : '-';
        runtimeInfo.elapsed_s = 0;
        runtimeInfo.eta_s = null;
        runtimeInfo.turn_duration_s = null;
        strokeBuffer = Array.isArray(msg.strokes) ? msg.strokes : [];
        runtimeInfo.strokes_committed = strokeBuffer.length;
        runtimeInfo.coverage_ratio = numberOr(msg.coverage_ratio, runtimeInfo.coverage_ratio);
        moduleStats = { proposed: {}, committed: {}, last_turn: {} };
        guidanceInfo = msg.guidance || null;
        stratumStats = msg.stratum_stats || {};
        territoryInfo = normalizeTerritories(msg.territories || territoryInfo);
        renderModulesPanel();
        continuationInfo = {
          resume_from: (msg.execution && msg.execution.resume_from) ? msg.execution.resume_from : document.getElementById('resume-from').value,
          frozen_strata: (msg.execution && msg.execution.frozen_strata) ? msg.execution.frozen_strata : [],
          branch_id: (msg.execution && msg.execution.branch_id) ? msg.execution.branch_id : document.getElementById('branch-id').value,
          parent_run_id: (msg.execution && msg.execution.parent_run_id) ? msg.execution.parent_run_id : document.getElementById('parent-run-id').value,
          chunk_index: numberOr(msg.execution && msg.execution.chunk_index, 0),
        };
        fitCanvas();
        renderGuidancePanel();
        renderStrataPanel();
        renderTerritoriesPanel();
        updateHud({
          running: true,
          current_turn: runtimeInfo.current_turn,
          current_phase: runtimeInfo.phase,
          strokes_committed: strokeBuffer.length,
          coverage_ratio: runtimeInfo.coverage_ratio,
          elapsed_s: 0,
          eta_s: null,
        });
        setStatus([
          'run started',
          `restored_strokes: ${strokeBuffer.length}`,
          `resume_from: ${continuationInfo.resume_from || '-'}`,
          `frozen_strata: ${(continuationInfo.frozen_strata || []).join(', ') || '-'}`,
        ].join('\\n'));
        setActionsNote('Run is active.');
        return;
      }

      if (msg.type === 'run_context') {
        const rng = msg.rng || {};
        const fb = msg.feedback || {};
        moduleNames = msg.modules || moduleNames;
        guidanceInfo = msg.guidance || guidanceInfo;
        territoryInfo = normalizeTerritories(msg.territories || territoryInfo);
        continuationInfo.resume_from = msg.resume_from || continuationInfo.resume_from;
        continuationInfo.frozen_strata = msg.frozen_strata || continuationInfo.frozen_strata;
        renderGuidancePanel();
        renderModulesPanel();
        renderTerritoriesPanel();
        const prev = document.getElementById('status').textContent;
        const lines = [
          `style_pack: ${msg.style_pack || '-'}`,
          `phase_schedule: ${msg.phase_schedule || '-'}`,
          `modules: ${moduleNames.length > 0 ? moduleNames.join(', ') : '-'}`,
          `rng.mode: ${rng.mode || rng.type || '-'}`,
          `rng.active_source: ${rng.active_source || '-'}`,
          `feedback.mode: ${fb.mode || '-'}`,
          `feedback.every_turns: ${fb.every_turns ?? '-'}`,
          `feedback.blend_strength: ${fb.blend_strength ?? '-'}`,
          `arnheim.mode: ${(msg.arnheim && msg.arnheim.mode) ? msg.arnheim.mode : '-'}`,
          `arnheim.stage: ${(msg.arnheim && msg.arnheim.last_stage_id) ? msg.arnheim.last_stage_id : '-'}`,
        ].join('\\n');
        document.getElementById('status').textContent = `${lines}\\n\\n${prev}`.slice(0, 2600);
        return;
      }

      if (msg.type === 'stroke_committed') {
        strokeBuffer.push(msg.stroke);
        redrawAll();
        return;
      }

      if (msg.type === 'turn') {
        const t = msg.turn || {};
        runState = 'running';
        runtimeInfo.running = true;
        runtimeInfo.current_turn = numberOr(t.turn, runtimeInfo.current_turn);
        runtimeInfo.phase = t.phase || runtimeInfo.phase;
        runtimeInfo.elapsed_s = numberOr(t.runtime && t.runtime.elapsed_s, runtimeInfo.elapsed_s);
        runtimeInfo.eta_s = (t.runtime && t.runtime.eta_s !== undefined) ? t.runtime.eta_s : runtimeInfo.eta_s;
        runtimeInfo.turn_duration_s = (t.runtime && t.runtime.turn_duration_s !== undefined)
          ? t.runtime.turn_duration_s
          : runtimeInfo.turn_duration_s;
        runtimeInfo.strokes_committed = numberOr(t.strokes_committed, runtimeInfo.strokes_committed);
        runtimeInfo.coverage_ratio = numberOr(t.coverage_ratio, runtimeInfo.coverage_ratio);

        if (t.module_totals) {
          moduleStats = normalizeModuleStats(t.module_totals);
        } else {
          moduleStats.last_turn = {
            turn: t.turn,
            phase: t.phase,
            proposals_by_agent: t.proposals_by_agent || {},
            committed_by_agent: t.committed_by_agent || {},
          };
        }
        if (t.stratum_stats) {
          stratumStats = t.stratum_stats;
        }
        if (t.territories) {
          territoryInfo = normalizeTerritories(t.territories);
        }

        updateHud({
          running: true,
          current_turn: runtimeInfo.current_turn,
          current_phase: runtimeInfo.phase,
          strokes_committed: runtimeInfo.strokes_committed,
          coverage_ratio: runtimeInfo.coverage_ratio,
          elapsed_s: runtimeInfo.elapsed_s,
          eta_s: runtimeInfo.eta_s,
        });
        renderRuntimePanel();
        renderModulesPanel();
        renderStrataPanel();
        renderTerritoriesPanel();
        redrawAll();

        const s = [
          `run: ${runState}`,
          `turn: ${t.turn}`,
          `phase: ${t.phase || '-'}`,
          `mode_faction: ${t.mode_faction}`,
          `proposals: ${t.proposal_count}`,
          `committed: ${t.committed_count}`,
          `strokes: ${t.strokes_committed}`,
          `coverage: ${Number(t.coverage_ratio || 0).toFixed(4)}`,
          `top_score: ${Number(t.top_score || 0).toFixed(4)}`,
          `proposals_by_agent: ${formatCounts(t.proposals_by_agent)}`,
          `committed_by_agent: ${formatCounts(t.committed_by_agent)}`,
        ].join('\\n');
        setStatus(s);
        return;
      }
      if (msg.type === 'feedback') {
        const f = msg.feedback || {};
        const now = new Date().toLocaleTimeString();
        const prev = document.getElementById('status').textContent;
        const line = `[${now}] feedback turn=${f.turn} applied=${f.applied} note=${f.note || '-'} source=${f.source || '-'}`;
        document.getElementById('status').textContent = `${line}\\n${prev}`.slice(0, 2600);
        return;
      }

      if (msg.type === 'arnheim_update') {
        const a = msg.arnheim || {};
        const now = new Date().toLocaleTimeString();
        const prev = document.getElementById('status').textContent;
        const edits = (a.recommended_edits || []).map((row) => row.action).join(', ') || '-';
        const line = `[${now}] arnheim stage=${a.stage_id || '-'} mode=${a.mode || '-'} selected=${a.selected_candidate_id || '-'} edits=${edits}`;
        document.getElementById('status').textContent = `${line}\\n${prev}`.slice(0, 2600);
        return;
      }

      if (msg.type === 'plotter_status') {
        const p = msg.status || {};
        const pos = p.position || {};
        const machine = pos.machine || [0, 0, 0];
        const work = pos.work || [0, 0, 0];
        const hm = p.heightmap || {};

        const lines = [
          `online: ${p.online}`,
          `remote_mode: ${p.remote_mode}`,
          `grbl_state: ${p.grbl_state}`,
          `queue: ${p.external_queue_size}`,
          `mpos: ${machine.map((v) => Number(v).toFixed(2)).join(', ')}`,
          `wpos: ${work.map((v) => Number(v).toFixed(2)).join(', ')}`,
          `heightmap: ${hm.enabled ? `on (${hm.name || 'unnamed'})` : 'off'}`,
          `dz@here: ${Number(hm.dz_here_mm || 0).toFixed(3)}`,
        ];
        setPlotter(lines.join('\\n'));
        return;
      }

      if (msg.type === 'plotter_event') {
        const ev = msg.event || {};
        const now = new Date().toLocaleTimeString();
        const prev = document.getElementById('plotter').textContent;
        document.getElementById('plotter').textContent = `${now} ${JSON.stringify(ev)}\\n\\n${prev}`.slice(0, 2600);
        return;
      }

      if (msg.type === 'run_completed') {
        runState = 'idle';
        runtimeInfo.running = false;
        const summary = msg.summary || {};
        runtimeInfo.strokes_committed = numberOr(summary.strokes_committed, runtimeInfo.strokes_committed);
        runtimeInfo.coverage_ratio = numberOr(summary.coverage_ratio, runtimeInfo.coverage_ratio);
        moduleStats = normalizeModuleStats(summary.module_stats || moduleStats);
        stratumStats = summary.stratum_stats || stratumStats;
        renderModulesPanel();
        continuationInfo.resume_from = summary.resume_from || continuationInfo.resume_from;
        continuationInfo.frozen_strata = summary.frozen_strata || continuationInfo.frozen_strata;
        renderGuidancePanel();
        renderStrataPanel();

        updateHud({
          running: false,
          current_turn: runtimeInfo.current_turn,
          current_phase: runtimeInfo.phase,
          strokes_committed: runtimeInfo.strokes_committed,
          coverage_ratio: runtimeInfo.coverage_ratio,
          elapsed_s: runtimeInfo.elapsed_s,
          eta_s: null,
        });

        setStatus([
          'run completed',
          `strokes: ${summary.strokes_committed}`,
          `coverage: ${Number(summary.coverage_ratio || 0).toFixed(4)}`,
          `feedback_events: ${summary.feedback_events ?? 0}`,
          `arnheim_events: ${summary.arnheim_events ?? 0}`,
          `style_pack: ${summary.style_pack || '-'}`,
          `rng_source: ${summary.rng_source || '-'}`,
          `preview_written: ${summary.preview_written ? 'yes' : 'no'}`,
          `preview_path: ${summary.preview_path || '-'}`,
          `session_dir: ${summary.session_dir || '-'}`,
        ].join('\\n'));
        setActionsNote('Run completed.');
        renderRuntimePanel();
        renderGuidancePanel();
        renderStrataPanel();
        return;
      }

      if (msg.type === 'run_error') {
        runState = 'idle';
        runtimeInfo.running = false;
        setStatus(`run error\\n${msg.error || 'unknown error'}`);
        setActionsNote('Run error.');
        renderRuntimePanel();
        return;
      }

      if (msg.type === 'run_cancelled') {
        runState = 'idle';
        runtimeInfo.running = false;
        setStatus('run cancelled');
        setActionsNote('Run cancelled.');
        renderRuntimePanel();
        return;
      }

      if (msg.type === 'idle') {
        applySnapshot(msg.snapshot || {});
        updateHud(msg.snapshot || {});
        setActionsNote('Idle.');
        return;
      }

      if (msg.type === 'cleared') {
        applySnapshot(msg.snapshot || {});
        runState = 'idle';
        setStatus('state cleared\\nready for a new run');
        setActionsNote('Canvas cleared.');
        renderRuntimePanel();
        return;
      }

      if (msg.type === 'ack') {
        const ok = Boolean(msg.ok);
        const line = ok ? `${msg.action}: ok` : `${msg.action}: error ${msg.error || 'unknown'}`;
        setActionsNote(line);
        if (!ok) {
          const prev = document.getElementById('status').textContent;
          document.getElementById('status').textContent = `${line}\\n${prev}`.slice(0, 2600);
        }
      }
    };

    ws.onclose = () => {
      wsConnected = false;
      setStatus('monitor disconnected');
      setActionsNote('Disconnected.');
      renderRuntimePanel();
    };

    ws.onerror = () => {
      setActionsNote('WebSocket error. Check console/server logs.');
    };

    setInterval(() => {
      updateActivityChip();
      renderRuntimePanel();

      const quietMs = Date.now() - lastMessageAt;
      if (
        ws.readyState === WebSocket.OPEN &&
        runState === 'running' &&
        quietMs > 2200 &&
        Date.now() - lastSnapshotRequestAt > 2000
      ) {
        requestSnapshot();
      }
    }, 600);

    window.addEventListener('resize', fitCanvas);
    const startBtn = document.getElementById('start-btn');
    const stopBtn = document.getElementById('stop-btn');
    const clearBtn = document.getElementById('clear-btn');
    const startBtnTop = document.getElementById('start-btn-top');
    const stopBtnTop = document.getElementById('stop-btn-top');
    const clearBtnTop = document.getElementById('clear-btn-top');
    const showZonesToggle = document.getElementById('show-zones');

    if (startBtn) startBtn.addEventListener('click', requestStart);
    if (stopBtn) stopBtn.addEventListener('click', requestStop);
    if (clearBtn) clearBtn.addEventListener('click', requestClear);
    if (startBtnTop) startBtnTop.addEventListener('click', requestStart);
    if (stopBtnTop) stopBtnTop.addEventListener('click', requestStop);
    if (clearBtnTop) clearBtnTop.addEventListener('click', requestClear);
    if (showZonesToggle) showZonesToggle.addEventListener('change', () => {
      redrawAll();
      renderTerritoriesPanel();
    });

    fitCanvas();
    renderRuntimePanel();
    renderModulesPanel();
    renderGuidancePanel();
    renderStrataPanel();
    renderTerritoriesPanel();
    updateActivityChip();
  </script>
</body>
</html>
"""


def create_app() -> FastAPI:
    app = FastAPI(title="Morphogenic Live Monitor")
    hub = MonitorHub()
    orchestrator = LiveOrchestrator(hub)

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse(HTML)

    @app.get("/api/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "ok": True,
                "running": orchestrator.running,
                "current_turn": orchestrator.current_turn,
                "current_phase": orchestrator.current_phase,
                "style_pack": orchestrator.style_pack,
                "strokes_committed": orchestrator.strokes_committed,
                "elapsed_s": orchestrator.elapsed_s,
                "eta_s": orchestrator.eta_s,
                "rng": orchestrator.rng_info,
                "feedback": orchestrator.feedback_info,
                "arnheim": orchestrator.arnheim_info,
                "guidance": orchestrator.current_guidance,
                "module_names": orchestrator.module_names,
                "module_stats": orchestrator.module_stats,
                "stratum_stats": orchestrator.current_stratum_stats,
                "resume_from": orchestrator.current_resume_from,
                "frozen_strata": orchestrator.current_frozen_strata,
                "last_completed_summary": orchestrator.last_completed_summary,
            }
        )

    @app.get("/api/snapshot")
    async def snapshot() -> JSONResponse:
        return JSONResponse(orchestrator.snapshot())

    @app.get("/api/last_completed")
    async def last_completed() -> JSONResponse:
        summary = orchestrator.last_completed_summary
        if summary is None:
            return JSONResponse({"ok": False, "error": "no completed run yet"}, status_code=404)
        return JSONResponse({"ok": True, "summary": summary})

    @app.post("/api/start")
    async def start(payload: dict[str, Any]) -> JSONResponse:
        try:
            request_payload = dict(payload.get("generator_request", payload))
            if "guidance" in payload and "guidance" not in request_payload:
                request_payload["guidance"] = payload["guidance"]
            if "resume_from" in payload and "resume_from" not in request_payload:
                request_payload["resume_from"] = payload["resume_from"]
            if "freeze_strata" in payload and "freeze_strata" not in request_payload:
                request_payload["freeze_strata"] = payload["freeze_strata"]
            await orchestrator.start(request_payload)
            return JSONResponse({"ok": True, "snapshot": orchestrator.snapshot()})
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/run_chunk")
    async def run_chunk(payload: dict[str, Any]) -> JSONResponse:
        try:
            request_payload = dict(payload.get("generator_request", payload))
            if "chunk_turns" in payload and "turns" not in request_payload:
                request_payload["chunk_turns"] = payload["chunk_turns"]
            if "run_id" in payload and "run_id" not in request_payload:
                request_payload["run_id"] = payload["run_id"]
            if "parent_run_id" in payload and "parent_run_id" not in request_payload:
                request_payload["parent_run_id"] = payload["parent_run_id"]
            if "branch_id" in payload and "branch_id" not in request_payload:
                request_payload["branch_id"] = payload["branch_id"]
            if "chunk_index" in payload and "chunk_index" not in request_payload:
                request_payload["chunk_index"] = payload["chunk_index"]
            if "guidance" in payload and "guidance" not in request_payload:
                request_payload["guidance"] = payload["guidance"]
            if "resume_from" in payload and "resume_from" not in request_payload:
                request_payload["resume_from"] = payload["resume_from"]
            if "freeze_strata" in payload and "freeze_strata" not in request_payload:
                request_payload["freeze_strata"] = payload["freeze_strata"]
            request_payload["execution_mode"] = "chunk-run"
            await orchestrator.start(request_payload)
            return JSONResponse({"ok": True, "snapshot": orchestrator.snapshot()})
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/stop")
    async def stop() -> JSONResponse:
        await orchestrator.stop()
        return JSONResponse({"ok": True})

    @app.post("/api/clear")
    async def clear() -> JSONResponse:
        try:
            snapshot = orchestrator.clear_state()
            await hub.broadcast({"type": "cleared", "snapshot": snapshot})
            return JSONResponse({"ok": True, "snapshot": snapshot})
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.websocket("/ui/ws")
    async def ws_ui(ws: WebSocket) -> None:
        await hub.connect(ws)
        try:
            await ws.send_text(json.dumps(orchestrator.snapshot()))
            while True:
                data = await ws.receive_text()
                message = json.loads(data)
                mtype = message.get("type")

                if mtype == "get_snapshot":
                    await ws.send_text(json.dumps(orchestrator.snapshot()))

                elif mtype == "start_run":
                    try:
                        await orchestrator.start(message.get("request", {}))
                        await ws.send_text(json.dumps({"type": "ack", "action": "start_run", "ok": True}))
                    except Exception as exc:
                        await ws.send_text(
                            json.dumps(
                                {
                                    "type": "ack",
                                    "action": "start_run",
                                    "ok": False,
                                    "error": str(exc),
                                }
                            )
                        )

                elif mtype == "run_chunk":
                    try:
                        payload = dict(message.get("request", {}))
                        payload["execution_mode"] = "chunk-run"
                        await orchestrator.start(payload)
                        await ws.send_text(json.dumps({"type": "ack", "action": "run_chunk", "ok": True}))
                    except Exception as exc:
                        await ws.send_text(
                            json.dumps(
                                {
                                    "type": "ack",
                                    "action": "run_chunk",
                                    "ok": False,
                                    "error": str(exc),
                                }
                            )
                        )

                elif mtype == "stop_run":
                    await orchestrator.stop()
                    await ws.send_text(json.dumps({"type": "ack", "action": "stop_run", "ok": True}))

                elif mtype == "clear_state":
                    try:
                        snapshot = orchestrator.clear_state()
                        await hub.broadcast({"type": "cleared", "snapshot": snapshot})
                        await ws.send_text(json.dumps({"type": "ack", "action": "clear_state", "ok": True}))
                    except Exception as exc:
                        await ws.send_text(
                            json.dumps(
                                {
                                    "type": "ack",
                                    "action": "clear_state",
                                    "ok": False,
                                    "error": str(exc),
                                }
                            )
                        )

        except WebSocketDisconnect:
            hub.disconnect(ws)
        except Exception:
            hub.disconnect(ws)

    return app


app = create_app()
