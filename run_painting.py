from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
import uuid

from painting_engine.config import EngineConfig, GCodeConfig
from painting_engine.critic_metrics import build_metrics_bundle, build_paths_bundle
from painting_engine.evaluator import ProposalEvaluator
from painting_engine.feedback import FeedbackConfig, FeedbackController
from painting_engine.gcode import export_gcode
from painting_engine.guidance import (
    apply_guidance_to_config,
    materialize_guidance_for_state,
    resolve_guidance_payload,
)
from painting_engine.preview import render_preview
from painting_engine.randomness import RNGConfig, build_rng
from painting_engine.scheduler import TurnScheduler
from painting_engine.session_state import (
    load_session_payload,
    restore_state_from_session,
    serialize_stroke,
)
from painting_engine.state import CanvasState
from painting_engine.style_packs import (
    STYLE_PACK_CHOICES,
    apply_style_pack_defaults,
    build_agents,
    phase_for_turn,
)


def aggregate_module_stats(turn_logs: list[dict[str, Any]]) -> dict[str, Any]:
    proposed: dict[str, int] = {}
    committed: dict[str, int] = {}
    last_turn: dict[str, Any] = {}

    for turn in turn_logs:
        turn_proposals = turn.get("proposals_by_agent", {})
        turn_committed = turn.get("committed_by_agent", {})
        for name, count in turn_proposals.items():
            proposed[name] = int(proposed.get(name, 0)) + int(count)
        for name, count in turn_committed.items():
            committed[name] = int(committed.get(name, 0)) + int(count)
        last_turn = {
            "turn": turn.get("turn"),
            "phase": turn.get("phase"),
            "proposals_by_agent": dict(turn_proposals),
            "committed_by_agent": dict(turn_committed),
        }

    return {
        "proposed": proposed,
        "committed": committed,
        "last_turn": last_turn,
    }


def aggregate_stratum_stats(strokes: list[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for stroke in strokes:
        stratum = str(getattr(stroke, "stratum", "field")).strip() or "field"
        counts[stratum] = counts.get(stratum, 0) + 1
    return counts


def parse_strata_csv(value: str) -> list[str]:
    items: list[str] = []
    for raw in str(value or "").split(","):
        item = raw.strip()
        if item:
            items.append(item)
    return items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Turn-based morphogenic painting engine with GRBL G-code export"
    )
    parser.add_argument("--width-mm", type=int, default=2500)
    parser.add_argument("--height-mm", type=int, default=2500)
    parser.add_argument("--turns", type=int, default=160)
    parser.add_argument("--mode", choices=["adversarial", "collaborative"], default="adversarial")
    parser.add_argument("--order-chaos-bias", type=float, default=0.5)
    parser.add_argument("--style-pack", choices=STYLE_PACK_CHOICES, default="triad-v1")
    parser.add_argument("--brush-width-mm", type=float, default=2.0)
    parser.add_argument("--proposals-per-agent", type=int, default=7)
    parser.add_argument("--commits-per-turn", type=int, default=2)
    parser.add_argument("--zone-count", type=int, default=0)
    parser.add_argument("--zone-relax-iterations", type=int, default=0)
    parser.add_argument("--zone-blend", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("output"))

    parser.add_argument("--safe-z-mm", type=float, default=5.0)
    parser.add_argument("--paint-z-mm", type=float, default=0.0)
    parser.add_argument("--travel-rate", type=int, default=2400)
    parser.add_argument("--paint-rate", type=int, default=1200)
    parser.add_argument("--plunge-rate", type=int, default=600)
    parser.add_argument("--no-invert-y", action="store_true")
    parser.add_argument("--no-preview", action="store_true")

    parser.add_argument(
        "--rng-source",
        choices=["local", "entropy-auto", "entropy-only"],
        default="local",
        help="Randomness source. entropy-auto falls back to local RNG if entropy hub is unavailable.",
    )
    parser.add_argument(
        "--entropy-latest-url",
        default="http://192.168.1.194:8080/latest",
        help="Entropy Hub /latest endpoint URL",
    )
    parser.add_argument("--entropy-timeout", type=float, default=0.8)
    parser.add_argument("--entropy-refresh-draws", type=int, default=96)

    parser.add_argument("--feedback-mode", choices=["none", "directory"], default="none")
    parser.add_argument(
        "--feedback-dir",
        type=Path,
        default=Path("feedback_frames"),
        help="When feedback-mode=directory, read the newest image from this directory.",
    )
    parser.add_argument("--feedback-every-turns", type=int, default=8)
    parser.add_argument("--feedback-strength", type=float, default=0.22)
    parser.add_argument(
        "--guidance-path",
        type=Path,
        default=None,
        help="Optional path to generator_guidance JSON.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional prior session.json to restore before continuing this run.",
    )
    parser.add_argument(
        "--freeze-strata",
        default="",
        help="Comma-separated strata to keep from prior state without generating new strokes into them.",
    )
    parser.add_argument("--run-id", default="")
    parser.add_argument("--parent-run-id", default="")
    parser.add_argument("--branch-id", default="")
    parser.add_argument("--chunk-turns", type=int, default=0)
    parser.add_argument("--chunk-index", type=int, default=0)
    parser.add_argument(
        "--no-metrics-bundle",
        action="store_true",
        help="Skip writing critic-ready metrics_bundle.json.",
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Print a machine-readable JSON run summary to stdout.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_id = str(args.run_id).strip() or f"run-{uuid.uuid4().hex[:12]}"
    parent_run_id = str(args.parent_run_id).strip() or None
    branch_id = str(args.branch_id).strip() or None
    chunk_turns = max(0, int(args.chunk_turns or 0))
    actual_turns = chunk_turns if chunk_turns > 0 else int(args.turns)
    execution_mode = "chunk-run" if chunk_turns > 0 else "full-run"
    chunk_index = max(0, int(args.chunk_index))
    frozen_strata = parse_strata_csv(args.freeze_strata)

    config = EngineConfig(
        width_mm=args.width_mm,
        height_mm=args.height_mm,
        brush_width_mm=args.brush_width_mm,
        turns=actual_turns,
        proposals_per_agent=args.proposals_per_agent,
        commits_per_turn=args.commits_per_turn,
        order_chaos_bias=max(0.0, min(1.0, args.order_chaos_bias)),
        mode=args.mode,
        zone_count=max(0, int(args.zone_count)),
        zone_relax_iterations=max(0, int(args.zone_relax_iterations)),
        zone_blend=max(0.0, min(1.0, float(args.zone_blend))),
        seed=args.seed,
        output_dir=args.output_dir,
    )
    apply_style_pack_defaults(args.style_pack, config)
    guidance_payload: dict[str, Any] | None = None
    resolved_guidance: dict[str, Any] | None = None
    guidance_applied: list[dict[str, Any]] = []
    if args.guidance_path is not None:
        guidance_payload = json.loads(args.guidance_path.read_text(encoding="utf-8"))
        resolved_guidance = resolve_guidance_payload(guidance_payload, style_pack=args.style_pack)

    gcode_config = GCodeConfig(
        safe_z_mm=args.safe_z_mm,
        paint_z_mm=args.paint_z_mm,
        travel_rate_mm_min=args.travel_rate,
        paint_rate_mm_min=args.paint_rate,
        plunge_rate_mm_min=args.plunge_rate,
        invert_y=not args.no_invert_y,
    )

    rng_config = RNGConfig(
        source=args.rng_source,
        seed=config.seed,
        entropy_latest_url=args.entropy_latest_url,
        entropy_timeout_s=max(0.1, float(args.entropy_timeout)),
        entropy_refresh_draws=max(1, int(args.entropy_refresh_draws)),
    )
    try:
        rng = build_rng(rng_config)
    except Exception as exc:
        raise SystemExit(f"Failed to initialize RNG source '{args.rng_source}': {exc}")

    feedback_config = FeedbackConfig(
        mode=args.feedback_mode,
        directory=args.feedback_dir,
        every_turns=max(1, int(args.feedback_every_turns)),
        blend_strength=max(0.0, min(1.0, float(args.feedback_strength))),
    )
    feedback = FeedbackController(feedback_config)

    state = CanvasState(config)
    resumed_from: dict[str, Any] | None = None
    resumed_turn_end = 0
    if args.resume_from is not None:
        prior_payload = load_session_payload(args.resume_from)
        resumed_from = restore_state_from_session(state, prior_payload)
        resumed_turn_end = int(resumed_from.get("restored_turn_end", 0) or 0)
        if parent_run_id is None:
            parent_run_id = str(resumed_from.get("source_run_id", "")).strip() or None
        if branch_id is None:
            prior_branch = resumed_from.get("source_branch_id")
            branch_id = (str(prior_branch).strip() if prior_branch is not None else "") or parent_run_id
    if resolved_guidance:
        resolved_guidance = materialize_guidance_for_state(resolved_guidance, state)
        guidance_applied = apply_guidance_to_config(config, resolved_guidance)
    state.set_global_controls((resolved_guidance or {}).get("control_targets"))
    if resolved_guidance:
        state.apply_regional_guidance(list(resolved_guidance.get("regional_directives", [])))
    agents = build_agents(style_pack=args.style_pack, config=config)

    scheduler = TurnScheduler(
        config=config,
        agents=agents,
        evaluator=ProposalEvaluator(config),
        rng=rng,
        before_turn_hook=feedback.before_turn,
        phase_fn=lambda turn, total: phase_for_turn(args.style_pack, turn, total),
        agent_weight_overrides=(resolved_guidance or {}).get("module_weight_overrides"),
        phase_biases=(resolved_guidance or {}).get("phase_biases"),
        frozen_strata=set(frozen_strata),
    )
    turn_logs = scheduler.run(
        state,
        start_turn=resumed_turn_end + 1,
        schedule_total_turns=resumed_turn_end + actual_turns,
    )

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    session_dir = config.output_dir / stamp
    gcode_path = session_dir / "painting.gcode"
    preview_path = session_dir / "preview.png"
    metadata_path = session_dir / "session.json"
    metrics_bundle_path = session_dir / "metrics_bundle.json"
    paths_bundle_path = session_dir / "paths_bundle.json"

    export_gcode(state.strokes, gcode_path, canvas_height_mm=config.height_mm, config=gcode_config)

    preview_written = False
    if not args.no_preview:
        preview_written = render_preview(preview_path, state)

    turn_log_dicts = [asdict(log) for log in turn_logs]
    module_stats = aggregate_module_stats(turn_log_dicts)
    stratum_stats = aggregate_stratum_stats(state.strokes)
    metrics_bundle_written = False
    paths_bundle_written = False
    if not args.no_metrics_bundle:
        metrics_bundle = build_metrics_bundle(
            committed=state.strokes,
            coverage_ratio=state.coverage_ratio(),
            config=config,
            run_id=run_id,
            parent_run_id=parent_run_id,
            branch_id=branch_id,
            style_pack=args.style_pack,
            execution_mode=execution_mode,
            chunk_index=chunk_index,
            turn_count_completed=actual_turns,
            module_stats=module_stats,
            source="run_painting.py",
            state=state,
        )
        metrics_bundle_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_bundle_path.write_text(json.dumps(metrics_bundle, indent=2), encoding="utf-8")
        metrics_bundle_written = True
        paths_bundle = build_paths_bundle(
            committed=state.strokes,
            coverage_ratio=state.coverage_ratio(),
            config=config,
            run_id=run_id,
            parent_run_id=parent_run_id,
            branch_id=branch_id,
            style_pack=args.style_pack,
            execution_mode=execution_mode,
            chunk_index=chunk_index,
            turn_count_completed=actual_turns,
            module_stats=module_stats,
            source="run_painting.py",
            state=state,
        )
        paths_bundle_path.write_text(json.dumps(paths_bundle, indent=2), encoding="utf-8")
        paths_bundle_written = True

    metadata = {
        "history_version": 3,
        "timestamp": stamp,
        "canvas": {
            "width_mm": config.width_mm,
            "height_mm": config.height_mm,
            "px_per_mm": config.px_per_mm,
            "brush_width_mm": config.brush_width_mm,
            "zone_count": config.zone_count,
            "zone_relax_iterations": config.zone_relax_iterations,
            "zone_blend": config.zone_blend,
        },
        "execution": {
            "run_id": run_id,
            "parent_run_id": parent_run_id,
            "branch_id": branch_id,
            "execution_mode": execution_mode,
            "chunk_index": chunk_index,
            "chunk_turns_requested": chunk_turns if chunk_turns > 0 else None,
            "turn_range": {
                "turn_start": resumed_turn_end + 1,
                "turn_end": resumed_turn_end + actual_turns,
            },
            "resume_supported": True,
            "resume_from": str(args.resume_from) if args.resume_from is not None else None,
            "frozen_strata": frozen_strata,
            "continued_from": resumed_from,
        },
        "engine": {
            "turns": config.turns,
            "mode": config.mode,
            "order_chaos_bias": config.order_chaos_bias,
            "seed": config.seed,
            "proposals_per_agent": config.proposals_per_agent,
            "commits_per_turn": config.commits_per_turn,
            "influence_cell_mm": config.influence_cell_mm,
            "zone_count": config.zone_count,
            "zone_relax_iterations": config.zone_relax_iterations,
            "zone_blend": config.zone_blend,
            "style_pack": args.style_pack,
            "phase_schedule": "seed/grow/disrupt/resolve"
            if args.style_pack in ("triad-v1", "network-v1", "hybrid-v1", "territorial-v1", "scalar-v1", "accretion-v1", "phyllotaxis-v1", "advection-v1", "transitions-v1")
            else "grow",
            "rng": rng.info() if hasattr(rng, "info") else {"type": "unknown"},
            "feedback": feedback.info(),
        },
        "gcode": asdict(gcode_config),
        "summary": {
            "stroke_count": len(state.strokes),
            "coverage_ratio": state.coverage_ratio(),
            "preview_written": preview_written,
            "metrics_bundle_written": metrics_bundle_written,
            "paths_bundle_written": paths_bundle_written,
            "feedback_events": len(feedback.events),
            "style_pack": args.style_pack,
            "module_stats": module_stats,
            "stratum_stats": stratum_stats,
            "territories": state.territory_summary(),
        },
        "metrics_bundle_path": str(metrics_bundle_path) if metrics_bundle_written else None,
        "paths_bundle_path": str(paths_bundle_path) if paths_bundle_written else None,
        "guidance": resolved_guidance,
        "guidance_applied": guidance_applied,
        "strokes": [serialize_stroke(stroke) for stroke in state.strokes],
        "turns": turn_log_dicts,
        "feedback_events": feedback.pop_new_events(),
    }

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if execution_mode == "chunk-run":
        result = {
            "ok": True,
            "protocol_version": "generator-chunk-result/v1",
            "result_type": "generator_chunk_result",
            "run_id": run_id,
            "parent_run_id": parent_run_id,
            "branch_id": branch_id,
            "history_version": 3,
            "chunk_index": chunk_index,
            "metrics_bundle_path": str(metrics_bundle_path) if metrics_bundle_written else None,
            "paths_bundle_path": str(paths_bundle_path) if paths_bundle_written else None,
            "turn_range": {
                "turn_start": resumed_turn_end + 1,
                "turn_end": resumed_turn_end + actual_turns,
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
            "summary": {
                "stroke_count_delta": len(state.strokes),
                "coverage_ratio": state.coverage_ratio(),
                "turn_count_completed": actual_turns,
                "preview_written": preview_written,
                "module_stats": module_stats,
                "stratum_stats": stratum_stats,
                "territories": state.territory_summary(),
            },
            "next_state_ref": {
                "resume_supported": True,
                "session_path": str(metadata_path),
            },
            "guidance_applied": guidance_applied,
            "continuation": {
                "resume_from": str(args.resume_from) if args.resume_from is not None else None,
                "continued_from": resumed_from,
                "frozen_strata": frozen_strata,
            },
            "rng": metadata["engine"]["rng"],
            "feedback": metadata["engine"]["feedback"],
        }
    else:
        result = {
            "ok": True,
            "protocol_version": "generator-run-result/v1",
            "result_type": "generator_run_result",
            "run_id": run_id,
            "parent_run_id": parent_run_id,
            "branch_id": branch_id,
            "history_version": 3,
            "execution_mode": execution_mode,
            "seed": args.seed,
            "style_pack": args.style_pack,
            "chunk_index": chunk_index,
            "metrics_bundle_path": str(metrics_bundle_path) if metrics_bundle_written else None,
            "paths_bundle_path": str(paths_bundle_path) if paths_bundle_written else None,
            "turn_range": {
                "turn_start": resumed_turn_end + 1,
                "turn_end": resumed_turn_end + actual_turns,
            },
            "artifacts": {
                "session_dir": str(session_dir),
                "gcode_path": str(gcode_path),
                "preview_path": str(preview_path) if preview_written else None,
                "metrics_bundle_path": str(metrics_bundle_path) if metrics_bundle_written else None,
                "paths_bundle_path": str(paths_bundle_path) if paths_bundle_written else None,
                "metadata_path": str(metadata_path),
            },
            "summary": {
                "stroke_count": len(state.strokes),
                "coverage_ratio": state.coverage_ratio(),
                "turn_count_completed": actual_turns,
                "preview_written": preview_written,
                "module_stats": module_stats,
                "stratum_stats": stratum_stats,
                "territories": state.territory_summary(),
            },
            "rng": metadata["engine"]["rng"],
            "feedback": metadata["engine"]["feedback"],
            "guidance_applied": guidance_applied,
            "provenance": {
                "resume_supported": True,
                "resume_from": str(args.resume_from) if args.resume_from is not None else None,
                "continued_from": resumed_from,
                "frozen_strata": frozen_strata,
            },
        }

    if args.json_summary:
        print(json.dumps(result, indent=2))
        return

    print(f"Session directory: {session_dir}")
    print(f"G-code: {gcode_path}")
    if preview_written:
        print(f"Preview: {preview_path}")
    else:
        print("Preview: skipped (Pillow not available or disabled)")
    print(f"Metadata: {metadata_path}")
    if metrics_bundle_written:
        print(f"Metrics bundle: {metrics_bundle_path}")
    if paths_bundle_written:
        print(f"Paths bundle: {paths_bundle_path}")
    print(f"Strokes committed: {len(state.strokes)}")
    print(f"Coverage ratio: {state.coverage_ratio():.4f}")


if __name__ == "__main__":
    main()
