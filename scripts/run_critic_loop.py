#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from painting_engine.critic_bridge import (
    infer_stage_id_from_critic_response,
    normalize_critic_response_to_guidance,
    summarize_critic_scores,
)


PANEL_MODULES = ["01-balance", "02-shape", "03-form", "05-space", "10-expression"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a local generate -> critique -> regenerate loop against artcritic-core."
    )
    parser.add_argument("--style-pack", default="hybrid-v1")
    parser.add_argument("--mode", choices=["adversarial", "collaborative"], default="adversarial")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", default="", help="Comma-separated seed panel, e.g. 17,29,53,81")
    parser.add_argument("--seed-start", type=int, default=None, help="Optional start seed for a contiguous panel")
    parser.add_argument("--seed-count", type=int, default=0, help="Run a contiguous seed panel starting at --seed-start or --seed")
    parser.add_argument("--turns", type=int, default=10, help="Turns for the initial seed run.")
    parser.add_argument("--chunk-turns", type=int, default=8, help="Turns for each guided continuation chunk.")
    parser.add_argument("--guided-iterations", type=int, default=1)
    parser.add_argument("--order-chaos-bias", type=float, default=0.5)
    parser.add_argument("--proposals-per-agent", type=int, default=7)
    parser.add_argument("--commits-per-turn", type=int, default=2)
    parser.add_argument("--freeze-strata", default="scaffold")
    parser.add_argument("--branch-id", default="critic-loop")
    parser.add_argument("--critic-set", default="arnheim_v1")
    parser.add_argument("--gate-mode", default="exploratory")
    parser.add_argument("--calibration-profile", default="none")
    parser.add_argument("--expires-after-turns", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("output/critic_loops"))
    parser.add_argument("--critic-exe", default="", help="Path to artcritic-core executable.")
    parser.add_argument("--preview", dest="preview", action="store_true", help="Write preview images during generator runs.")
    parser.add_argument("--no-preview", dest="preview", action="store_false", help="Skip preview images and preview contact sheet.")
    parser.set_defaults(preview=True)
    parser.add_argument("--stop-on-pass", action="store_true", help="Stop once the critic reports no failing modules.")
    parser.add_argument(
        "--accept-min-aggregate-delta",
        type=float,
        default=None,
        help="Optional minimum final aggregate delta required for acceptance.",
    )
    parser.add_argument(
        "--accept-module-floor",
        action="append",
        default=[],
        help="Repeatable MODULE:SCORE rule requiring the final module score to stay above SCORE.",
    )
    parser.add_argument(
        "--accept-module-delta-floor",
        action="append",
        default=[],
        help="Repeatable MODULE:DELTA rule requiring final-minus-seed module delta to stay above DELTA.",
    )
    parser.add_argument(
        "--accept-require-pass",
        action="append",
        default=[],
        help="Repeatable module id that must gate-pass in the final critic result.",
    )
    parser.add_argument(
        "--accept-max-new-failures",
        type=int,
        default=None,
        help="Optional maximum count of modules that may regress from pass to fail.",
    )
    parser.add_argument(
        "--accept-best-iteration",
        action="store_true",
        help="When acceptance rules are configured, select the best accepted guided iteration instead of forcing the final iteration to be the winner.",
    )
    return parser.parse_args()


def repo_root() -> Path:
    return ROOT


def parse_seed_values(args: argparse.Namespace) -> list[int]:
    raw = str(args.seeds or "").strip()
    if raw:
        values: list[int] = []
        seen: set[int] = set()
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            value = int(token)
            if value not in seen:
                values.append(value)
                seen.add(value)
        if values:
            return values
    if int(args.seed_count or 0) > 0:
        start = int(args.seed_start if args.seed_start is not None else args.seed)
        count = max(1, int(args.seed_count))
        return [start + offset for offset in range(count)]
    return [int(args.seed)]


def _split_csv_tokens(items: list[str]) -> list[str]:
    out: list[str] = []
    for raw in items:
        for token in str(raw or "").split(","):
            token = token.strip()
            if token:
                out.append(token)
    return out


def parse_module_thresholds(items: list[str], *, flag_name: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for token in _split_csv_tokens(items):
        if ":" not in token:
            raise SystemExit(f"{flag_name} entries must look like MODULE:VALUE. Got: {token}")
        module_id, raw_value = token.split(":", 1)
        module_id = module_id.strip()
        if not module_id:
            raise SystemExit(f"{flag_name} entries must include a module id. Got: {token}")
        try:
            out[module_id] = float(raw_value.strip())
        except ValueError as exc:
            raise SystemExit(f"{flag_name} value must be numeric. Got: {token}") from exc
    return out


def parse_module_id_list(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for token in _split_csv_tokens(items):
        if token not in seen:
            out.append(token)
            seen.add(token)
    return out


def build_acceptance_rules(args: argparse.Namespace) -> dict[str, Any]:
    rules = {
        "min_aggregate_delta": args.accept_min_aggregate_delta,
        "module_score_floors": parse_module_thresholds(args.accept_module_floor, flag_name="--accept-module-floor"),
        "module_delta_floors": parse_module_thresholds(args.accept_module_delta_floor, flag_name="--accept-module-delta-floor"),
        "required_pass_modules": parse_module_id_list(args.accept_require_pass),
        "max_new_failures": None if args.accept_max_new_failures is None else max(0, int(args.accept_max_new_failures)),
        "accept_best_iteration": bool(args.accept_best_iteration),
    }
    rules["configured"] = bool(
        rules["min_aggregate_delta"] is not None
        or rules["module_score_floors"]
        or rules["module_delta_floors"]
        or rules["required_pass_modules"]
        or rules["max_new_failures"] is not None
    )
    return rules


def resolve_critic_executable(raw_value: str) -> str:
    explicit = str(raw_value or "").strip()
    if explicit:
        return explicit
    preferred_candidates = (
        Path("/Users/kevin/Development/artcritic-core/.venv/bin/artcritic-core"),
        Path("/Users/kevin/Development/artcritic-core/.venv/bin/arnheim-critic-core"),
        Path("/Users/kevin/Development/arnheim-critic-core/.venv/bin/arnheim-critic-core"),
    )
    for bundled in preferred_candidates:
        if bundled.exists():
            return str(bundled)
    for binary_name in ("artcritic-core", "arnheim-critic-core"):
        on_path = shutil.which(binary_name)
        if on_path:
            return on_path
    raise SystemExit("Could not find artcritic-core. Pass --critic-exe explicitly.")


def run_json_command(cmd: list[str], *, cwd: Path) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            "Command failed\n"
            f"cmd: {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )
    text = proc.stdout.strip()
    if not text:
        raise RuntimeError(f"Command produced no JSON output: {' '.join(cmd)}")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse JSON output from {' '.join(cmd)}\n{text}") from exc


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_generator(
    *,
    label: str,
    out_dir: Path,
    args: argparse.Namespace,
    seed: int,
    turns: int,
    chunk_turns: int,
    chunk_index: int,
    resume_from: Path | None = None,
    guidance_path: Path | None = None,
    parent_run_id: str | None = None,
    branch_id: str | None = None,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "run_painting.py",
        "--style-pack",
        args.style_pack,
        "--mode",
        args.mode,
        "--seed",
        str(seed),
        "--turns",
        str(turns),
        "--order-chaos-bias",
        str(args.order_chaos_bias),
        "--proposals-per-agent",
        str(args.proposals_per_agent),
        "--commits-per-turn",
        str(args.commits_per_turn),
        "--output-dir",
        str(out_dir),
        "--json-summary",
    ]
    if not args.preview:
        cmd.append("--no-preview")
    if chunk_turns > 0:
        cmd.extend(["--chunk-turns", str(chunk_turns), "--chunk-index", str(chunk_index)])
    if resume_from is not None:
        cmd.extend(["--resume-from", str(resume_from)])
    if guidance_path is not None:
        cmd.extend(["--guidance-path", str(guidance_path)])
    if parent_run_id:
        cmd.extend(["--parent-run-id", str(parent_run_id)])
    if branch_id:
        cmd.extend(["--branch-id", str(branch_id)])
    if resume_from is not None and args.freeze_strata.strip():
        cmd.extend(["--freeze-strata", args.freeze_strata.strip()])

    result = run_json_command(cmd, cwd=repo_root())
    result["_label"] = label
    return result


def evaluate_metrics(
    *,
    artifact_path: Path,
    critic_exe: str,
    critic_set: str,
    gate_mode: str,
    calibration_profile: str,
    output_path: Path,
) -> dict[str, Any]:
    artifact_payload = load_json(artifact_path)
    bundle_type = str(artifact_payload.get("bundle_type", "")).strip()
    input_mode = str(artifact_payload.get("input_mode", "")).strip()
    if bundle_type == "generator_path_bundle" or input_mode == "paths":
        input_flag = "--paths-path"
    else:
        input_flag = "--metrics-path"

    cmd = [
        critic_exe,
        "evaluate-integration",
        input_flag,
        str(artifact_path),
        "--critic-set",
        critic_set,
        "--gate-mode",
        gate_mode,
        "--calibration-profile",
        calibration_profile,
    ]
    response = run_json_command(cmd, cwd=repo_root())
    output_path.write_text(json.dumps(response, indent=2), encoding="utf-8")
    return response


def resolve_artifact_path(path_text: str | None) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    if path.is_absolute():
        return path
    return repo_root() / path


def resolve_critic_input_artifact(result: dict[str, Any]) -> Path | None:
    preferred = resolve_artifact_path(result.get("paths_bundle_path"))
    if preferred is not None:
        return preferred

    artifacts = result.get("artifacts", {})
    if isinstance(artifacts, dict):
        preferred = resolve_artifact_path(artifacts.get("paths_bundle_path"))
        if preferred is not None:
            return preferred

    legacy = resolve_artifact_path(result.get("metrics_bundle_path"))
    if legacy is not None:
        return legacy
    if isinstance(artifacts, dict):
        return resolve_artifact_path(artifacts.get("metrics_bundle_path"))
    return None


def module_score_map(response: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(response, dict):
        return {}
    out: dict[str, float] = {}
    for item in response.get("module_scores", []):
        if not isinstance(item, dict):
            continue
        chapter_id = str(item.get("chapter_id", "")).strip()
        if not chapter_id:
            continue
        try:
            out[chapter_id] = float(item.get("score", 0.0))
        except (TypeError, ValueError):
            out[chapter_id] = 0.0
    return out


def module_pass_map(response: dict[str, Any] | None) -> dict[str, bool]:
    if not isinstance(response, dict):
        return {}
    out: dict[str, bool] = {}
    for item in response.get("module_scores", []):
        if not isinstance(item, dict):
            continue
        chapter_id = str(item.get("chapter_id", "")).strip()
        if not chapter_id:
            continue
        gate_passed = item.get("gate_passed")
        if isinstance(gate_passed, bool):
            out[chapter_id] = gate_passed
            continue
        try:
            score = float(item.get("score", 0.0))
            threshold = float(item.get("gate_threshold", 2.0))
            out[chapter_id] = score >= threshold
        except (TypeError, ValueError):
            out[chapter_id] = False
    return out


def evaluate_acceptance(
    *,
    aggregate_delta: float,
    seed_scores: dict[str, float],
    final_scores: dict[str, float],
    seed_passes: dict[str, bool],
    final_passes: dict[str, bool],
    rules: dict[str, Any] | None,
) -> dict[str, Any]:
    configured = bool((rules or {}).get("configured"))
    new_failures = sorted(
        module_id
        for module_id, did_pass in seed_passes.items()
        if did_pass and not final_passes.get(module_id, False)
    )
    if not configured:
        return {
            "configured": False,
            "accepted": None,
            "new_failures": new_failures,
            "checks": [],
        }

    checks: list[dict[str, Any]] = []

    min_aggregate_delta = rules.get("min_aggregate_delta")
    if min_aggregate_delta is not None:
        actual = float(aggregate_delta)
        checks.append(
            {
                "kind": "aggregate_delta_floor",
                "required": float(min_aggregate_delta),
                "actual": round(actual, 6),
                "passed": actual >= float(min_aggregate_delta),
            }
        )

    for module_id, floor in sorted((rules.get("module_score_floors") or {}).items()):
        actual = float(final_scores.get(module_id, 0.0))
        checks.append(
            {
                "kind": "module_score_floor",
                "module_id": module_id,
                "required": float(floor),
                "actual": round(actual, 6),
                "passed": actual >= float(floor),
            }
        )

    for module_id, floor in sorted((rules.get("module_delta_floors") or {}).items()):
        actual = float(final_scores.get(module_id, 0.0)) - float(seed_scores.get(module_id, 0.0))
        checks.append(
            {
                "kind": "module_delta_floor",
                "module_id": module_id,
                "required": float(floor),
                "actual": round(actual, 6),
                "passed": actual >= float(floor),
            }
        )

    for module_id in rules.get("required_pass_modules") or []:
        actual = bool(final_passes.get(module_id, False))
        checks.append(
            {
                "kind": "module_must_pass",
                "module_id": module_id,
                "required": True,
                "actual": actual,
                "passed": actual,
            }
        )

    max_new_failures = rules.get("max_new_failures")
    if max_new_failures is not None:
        checks.append(
            {
                "kind": "max_new_failures",
                "required": int(max_new_failures),
                "actual": len(new_failures),
                "passed": len(new_failures) <= int(max_new_failures),
            }
        )

    accepted = all(bool(item.get("passed")) for item in checks)
    return {
        "configured": True,
        "accepted": accepted,
        "new_failures": new_failures,
        "checks": checks,
    }


def compare_evaluations(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    prev_scores = module_score_map(previous)
    curr_scores = module_score_map(current)
    keys = sorted(set(prev_scores) | set(curr_scores))
    return {
        "aggregate_score_delta": float(current["summary"]["aggregate_score"]) - float(previous["summary"]["aggregate_score"]),
        "module_score_deltas": {
            key: round(float(curr_scores.get(key, 0.0)) - float(prev_scores.get(key, 0.0)), 6)
            for key in keys
        },
        "previous_failing_modules": summarize_critic_scores(previous).get("failing_modules", []),
        "current_failing_modules": summarize_critic_scores(current).get("failing_modules", []),
    }


def build_preview_contact_sheet(entries: list[tuple[str, Path]], output_path: Path) -> Path | None:
    if not entries:
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return None

    tile_w = 420
    tile_h = 420
    label_h = 28
    pad = 18
    cols = min(2, max(1, len(entries)))
    rows = int(math.ceil(len(entries) / cols))
    canvas = Image.new(
        "RGB",
        (cols * tile_w + (cols + 1) * pad, rows * (tile_h + label_h) + (rows + 1) * pad),
        (247, 245, 240),
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for index, (label, preview_path) in enumerate(entries):
        col = index % cols
        row = index // cols
        x0 = pad + col * (tile_w + pad)
        y0 = pad + row * (tile_h + label_h + pad)
        with Image.open(preview_path) as img:
            tile = img.convert("RGB")
            tile.thumbnail((tile_w, tile_h))
            ox = x0 + (tile_w - tile.width) // 2
            oy = y0 + (tile_h - tile.height) // 2
            canvas.paste(tile, (ox, oy))
        draw.rectangle((x0, y0, x0 + tile_w, y0 + tile_h), outline=(200, 193, 182), width=1)
        draw.text((x0, y0 + tile_h + 6), label, fill=(60, 58, 54), font=font)

    canvas.save(output_path)
    return output_path


def render_summary_markdown(manifest: dict[str, Any]) -> str:
    lines: list[str] = ["# Critic Loop Summary", ""]
    config = manifest.get("config", {})
    acceptance_rules = config.get("acceptance_rules") or {}
    lines.extend(
        [
            "## Config",
            "",
            f"- style pack: `{config.get('style_pack')}`",
            f"- mode: `{config.get('mode')}`",
            f"- seed: `{config.get('seed')}`",
            f"- seed turns: `{config.get('turns')}`",
            f"- chunk turns: `{config.get('chunk_turns')}`",
            f"- guided iterations requested: `{config.get('guided_iterations')}`",
            f"- freeze strata: `{config.get('freeze_strata')}`",
            f"- previews enabled: `{config.get('preview')}`",
            "",
        ]
    )
    if acceptance_rules.get("configured"):
        lines.extend(
            [
                "## Acceptance Rules",
                "",
                f"- min aggregate delta: `{acceptance_rules.get('min_aggregate_delta')}`",
                f"- module score floors: `{json.dumps(acceptance_rules.get('module_score_floors', {}), sort_keys=True)}`",
                f"- module delta floors: `{json.dumps(acceptance_rules.get('module_delta_floors', {}), sort_keys=True)}`",
                f"- required passing modules: `{', '.join(acceptance_rules.get('required_pass_modules', [])) or 'none'}`",
                f"- max new failures: `{acceptance_rules.get('max_new_failures')}`",
                f"- accept best iteration: `{acceptance_rules.get('accept_best_iteration')}`",
                "",
            ]
        )
    preview_sheet = manifest.get("preview_sheet_path")
    if preview_sheet:
        lines.extend(["## Preview Sheet", "", f"- contact sheet: `{preview_sheet}`", ""])
    seed = manifest.get("seed", {})
    seed_summary = seed.get("critic_summary", {})
    seed_result = seed.get("generator_result", {})
    lines.extend(
        [
            "## Seed",
            "",
            f"- run id: `{seed_result.get('run_id')}`",
            f"- inferred stage: `{seed.get('stage_inferred')}`",
            f"- aggregate score: `{seed_summary.get('aggregate_score')}`",
            f"- failing modules: `{', '.join(seed_summary.get('failing_modules', [])) or 'none'}`",
            f"- recommended actions: `{', '.join(seed_summary.get('recommended_actions', [])) or 'none'}`",
            f"- preview: `{seed_result.get('artifacts', {}).get('preview_path')}`",
            "",
        ]
    )

    if manifest.get("iterations"):
        lines.extend(["## Iterations", ""])
    for iteration in manifest.get("iterations", []):
        critic_summary = iteration.get("critic_summary", {})
        comparison = iteration.get("comparison", {})
        generator_result = iteration.get("generator_result", {})
        stratum_stats = generator_result.get("summary", {}).get("stratum_stats", {})
        lines.extend(
            [
                f"### Iteration {iteration.get('iteration_index')}",
                "",
                f"- guidance stage: `{iteration.get('guidance_stage_id')}`",
                f"- run id: `{generator_result.get('run_id')}`",
                f"- aggregate score: `{critic_summary.get('aggregate_score')}`",
                f"- aggregate delta: `{comparison.get('aggregate_score_delta')}`",
                f"- failing modules: `{', '.join(critic_summary.get('failing_modules', [])) or 'none'}`",
                f"- actions: `{', '.join(critic_summary.get('recommended_actions', [])) or 'none'}`",
                f"- strata: `{json.dumps(stratum_stats, sort_keys=True)}`",
                f"- preview: `{generator_result.get('artifacts', {}).get('preview_path')}`",
                "",
                "| Module | Delta |",
                "|---|---:|",
            ]
        )
        for module_id, delta in sorted((comparison.get("module_score_deltas") or {}).items()):
            lines.append(f"| `{module_id}` | `{delta}` |")
        lines.append("")
    result_summary = manifest.get("result_summary") or {}
    acceptance = result_summary.get("acceptance") or {}
    selected = result_summary.get("selected_checkpoint") or {}
    if acceptance.get("configured"):
        lines.extend(
            [
                "## Acceptance",
                "",
                f"- accepted: `{acceptance.get('accepted')}`",
                f"- new failures: `{', '.join(acceptance.get('new_failures', [])) or 'none'}`",
                f"- selected checkpoint: `{selected.get('label') or 'final'}`",
                "",
                "| Check | Target | Required | Actual | Passed |",
                "|---|---|---:|---:|---|",
            ]
        )
        for check in acceptance.get("checks", []):
            target = check.get("module_id") or "global"
            lines.append(
                "| `{}` | `{}` | `{}` | `{}` | `{}` |".format(
                    check.get("kind"),
                    target,
                    check.get("required"),
                    check.get("actual"),
                    check.get("passed"),
                )
            )
        lines.append("")
    return "\n".join(lines)


def final_iteration_entry(manifest: dict[str, Any]) -> dict[str, Any] | None:
    iterations = manifest.get("iterations") or []
    if iterations:
        return iterations[-1]
    return None


def checkpoint_entries(loop_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seed = loop_manifest.get("seed") or {}
    entries.append(
        {
            "kind": "seed",
            "label": "seed",
            "iteration_index": 0,
            "stage_id": seed.get("stage_inferred"),
            "critic_path": seed.get("critic_path"),
            "generator_result": seed.get("generator_result"),
            "critic_summary": seed.get("critic_summary"),
        }
    )
    for iteration in loop_manifest.get("iterations") or []:
        entries.append(
            {
                "kind": "iteration",
                "label": f'iteration-{int(iteration.get("iteration_index", 0)):02d}',
                "iteration_index": int(iteration.get("iteration_index", 0)),
                "stage_id": iteration.get("guidance_stage_id"),
                "critic_path": iteration.get("critic_path"),
                "generator_result": iteration.get("generator_result"),
                "critic_summary": iteration.get("critic_summary"),
            }
        )
    return entries


def summarize_checkpoint_candidates(
    loop_manifest: dict[str, Any],
    *,
    acceptance_rules: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    seed_critic = load_json(Path(loop_manifest["seed"]["critic_path"]))
    seed_summary = summarize_critic_scores(seed_critic)
    seed_scores = module_score_map(seed_critic)
    seed_passes = module_pass_map(seed_critic)
    candidates: list[dict[str, Any]] = []
    for entry in checkpoint_entries(loop_manifest):
        critic = load_json(Path(entry["critic_path"]))
        summary = summarize_critic_scores(critic)
        scores = module_score_map(critic)
        passes = module_pass_map(critic)
        aggregate_delta = round(float(summary.get("aggregate_score", 0.0)) - float(seed_summary.get("aggregate_score", 0.0)), 6)
        acceptance = evaluate_acceptance(
            aggregate_delta=aggregate_delta,
            seed_scores=seed_scores,
            final_scores=scores,
            seed_passes=seed_passes,
            final_passes=passes,
            rules=acceptance_rules,
        )
        candidates.append(
            {
                "kind": entry["kind"],
                "label": entry["label"],
                "iteration_index": entry["iteration_index"],
                "stage_id": entry.get("stage_id"),
                "aggregate_score": summary.get("aggregate_score"),
                "aggregate_delta": aggregate_delta,
                "failing_modules": summary.get("failing_modules", []),
                "module_scores": scores,
                "module_passes": passes,
                "acceptance": acceptance,
                "critic_path": entry["critic_path"],
                "generator_result": entry.get("generator_result"),
                "critic_summary": summary,
            }
        )
    return candidates


def render_panel_summary_markdown(panel_manifest: dict[str, Any]) -> str:
    lines: list[str] = ["# Multi-Seed Critic Loop Summary", ""]
    config = panel_manifest.get("config", {})
    aggregate = panel_manifest.get("aggregate", {})
    seeds = panel_manifest.get("seeds", [])
    acceptance_rules = panel_manifest.get("acceptance_rules") or {}
    lines.extend(
        [
            "## Config",
            "",
            f"- style pack: `{config.get('style_pack')}`",
            f"- mode: `{config.get('mode')}`",
            f"- seeds: `{', '.join(str(seed) for seed in seeds)}`",
            f"- seed turns: `{config.get('turns')}`",
            f"- chunk turns: `{config.get('chunk_turns')}`",
            f"- guided iterations requested: `{config.get('guided_iterations')}`",
            f"- freeze strata: `{config.get('freeze_strata')}`",
            f"- previews enabled: `{config.get('preview')}`",
            "",
        ]
    )
    if acceptance_rules.get("configured"):
        lines.extend(
            [
                "## Acceptance Rules",
                "",
                f"- min aggregate delta: `{acceptance_rules.get('min_aggregate_delta')}`",
                f"- module score floors: `{json.dumps(acceptance_rules.get('module_score_floors', {}), sort_keys=True)}`",
                f"- module delta floors: `{json.dumps(acceptance_rules.get('module_delta_floors', {}), sort_keys=True)}`",
                f"- required passing modules: `{', '.join(acceptance_rules.get('required_pass_modules', [])) or 'none'}`",
                f"- max new failures: `{acceptance_rules.get('max_new_failures')}`",
                f"- accept best iteration: `{acceptance_rules.get('accept_best_iteration')}`",
                "",
                "## Acceptance",
                "",
                f"- accepted seeds: `{aggregate.get('accepted_count')}`",
                f"- rejected seeds: `{aggregate.get('rejected_count')}`",
                f"- acceptance rate: `{aggregate.get('acceptance_rate')}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Aggregate",
            "",
            f"- runs: `{aggregate.get('run_count')}`",
            f"- mean aggregate delta: `{aggregate.get('mean_aggregate_delta')}`",
            f"- median aggregate delta: `{aggregate.get('median_aggregate_delta')}`",
            f"- positive aggregate deltas: `{aggregate.get('positive_aggregate_delta_count')}`",
            f"- non-positive aggregate deltas: `{aggregate.get('non_positive_aggregate_delta_count')}`",
            "",
            "## Module Summary",
            "",
            "| Module | Mean Delta | Median Delta | Improved Seeds | Final Passes | Seed Passes | New Regressions |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for module_id, stats in (aggregate.get("module_summary") or {}).items():
        lines.append(
            "| `{}` | `{}` | `{}` | `{}` | `{}` | `{}` | `{}` |".format(
                module_id,
                stats.get("mean_delta"),
                stats.get("median_delta"),
                stats.get("improved_count"),
                stats.get("final_pass_count"),
                stats.get("seed_pass_count"),
                stats.get("pass_to_fail_count"),
            )
        )
    lines.extend(
        [
            "",
            "## Seed Results",
            "",
            "| Seed | Accepted | Selected | Stage | Aggregate Delta | Seed Failing | Final Failing | 01 | 02 | 03 | 05 | 10 |",
            "|---|---|---|---|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in panel_manifest.get("results", []):
        score_deltas = row.get("module_deltas") or {}
        acceptance = row.get("acceptance") or {}
        accepted = acceptance.get("accepted")
        accepted_label = "n/a" if accepted is None else str(accepted).lower()
        selected = row.get("selected_checkpoint") or {}
        lines.append(
            "| `{}` | `{}` | `{}` | `{}` | `{}` | `{}` | `{}` | `{}` | `{}` | `{}` | `{}` | `{}` |".format(
                row.get("seed"),
                accepted_label,
                selected.get("label") or "final",
                row.get("final_stage") or "none",
                row.get("aggregate_delta"),
                ", ".join(row.get("seed_failing_modules") or []) or "none",
                ", ".join(row.get("final_failing_modules") or []) or "none",
                score_deltas.get("01-balance"),
                score_deltas.get("02-shape"),
                score_deltas.get("03-form"),
                score_deltas.get("05-space"),
                score_deltas.get("10-expression"),
            )
        )
    lines.append("")
    return "\n".join(lines)


def run_single_loop(
    *,
    args: argparse.Namespace,
    loop_root: Path,
    critic_exe: str,
    seed: int,
    branch_id: str,
    acceptance_rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    loop_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "protocol_version": "critic-loop-run/v1",
        "loop_root": str(loop_root),
        "critic_executable": critic_exe,
        "config": {
            "style_pack": args.style_pack,
            "mode": args.mode,
            "seed": seed,
            "turns": args.turns,
            "chunk_turns": args.chunk_turns,
            "guided_iterations": args.guided_iterations,
            "freeze_strata": args.freeze_strata,
            "branch_id": branch_id,
            "critic_set": args.critic_set,
            "gate_mode": args.gate_mode,
            "calibration_profile": args.calibration_profile,
            "preview": args.preview,
            "acceptance_rules": acceptance_rules or {"configured": False},
        },
        "seed": {},
        "iterations": [],
    }

    seed_result = run_generator(
        label="seed",
        out_dir=loop_root / "seed",
        args=args,
        seed=seed,
        turns=args.turns,
        chunk_turns=0,
        chunk_index=0,
        branch_id=None,
    )
    seed_metrics = resolve_critic_input_artifact(seed_result)
    seed_session = resolve_artifact_path(seed_result.get("artifacts", {}).get("metadata_path"))
    if seed_metrics is None or seed_session is None:
        raise RuntimeError("Seed generator run did not produce expected session or metrics artifacts.")

    seed_critic_path = loop_root / "seed_critic.json"
    seed_critic = evaluate_metrics(
        artifact_path=seed_metrics,
        critic_exe=critic_exe,
        critic_set=args.critic_set,
        gate_mode=args.gate_mode,
        calibration_profile=args.calibration_profile,
        output_path=seed_critic_path,
    )
    manifest["seed"] = {
        "generator_result": seed_result,
        "critic_path": str(seed_critic_path),
        "critic_summary": summarize_critic_scores(seed_critic),
        "stage_inferred": infer_stage_id_from_critic_response(seed_critic),
    }

    current_session = seed_session
    current_result = seed_result
    current_critic = seed_critic
    parent_run_id = str(seed_result.get("run_id", "")).strip() or None

    for iteration_index in range(1, max(0, int(args.guided_iterations)) + 1):
        source_label = "seed_critic.json" if iteration_index == 1 else f"iteration_{iteration_index - 1:02d}_critic.json"
        guidance = normalize_critic_response_to_guidance(
            current_critic,
            source_run_id=str(current_result.get("run_id", "")).strip() or None,
            response_path=str(loop_root / source_label),
            expires_after_turns=args.expires_after_turns,
            intent=f"critic-guided refinement iteration {iteration_index}",
        )
        guidance_path = loop_root / f"iteration_{iteration_index:02d}_guidance.json"
        guidance_path.write_text(json.dumps(guidance, indent=2), encoding="utf-8")

        guided_result = run_generator(
            label=f"iteration-{iteration_index:02d}",
            out_dir=loop_root / f"iteration_{iteration_index:02d}_generator",
            args=args,
            seed=seed,
            turns=args.turns,
            chunk_turns=args.chunk_turns,
            chunk_index=iteration_index,
            resume_from=current_session,
            guidance_path=guidance_path,
            parent_run_id=parent_run_id,
            branch_id=branch_id,
        )
        guided_metrics = resolve_critic_input_artifact(guided_result)
        guided_session = resolve_artifact_path(guided_result.get("artifacts", {}).get("metadata_path"))
        if guided_metrics is None or guided_session is None:
            raise RuntimeError(f"Guided iteration {iteration_index} did not produce expected artifacts.")

        critic_path = loop_root / f"iteration_{iteration_index:02d}_critic.json"
        guided_critic = evaluate_metrics(
            artifact_path=guided_metrics,
            critic_exe=critic_exe,
            critic_set=args.critic_set,
            gate_mode=args.gate_mode,
            calibration_profile=args.calibration_profile,
            output_path=critic_path,
        )

        comparison = compare_evaluations(current_critic, guided_critic)
        compare_path = loop_root / f"iteration_{iteration_index:02d}_compare.json"
        compare_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

        manifest["iterations"].append(
            {
                "iteration_index": iteration_index,
                "guidance_path": str(guidance_path),
                "guidance_stage_id": guidance.get("stage_id"),
                "generator_result": guided_result,
                "critic_path": str(critic_path),
                "critic_summary": summarize_critic_scores(guided_critic),
                "compare_path": str(compare_path),
                "comparison": comparison,
            }
        )

        current_session = guided_session
        current_result = guided_result
        current_critic = guided_critic

        if args.stop_on_pass and not summarize_critic_scores(guided_critic).get("failing_modules"):
            break

    preview_entries: list[tuple[str, Path]] = []
    if args.preview:
        seed_preview = resolve_artifact_path(seed_result.get("artifacts", {}).get("preview_path"))
        if seed_preview is not None and seed_preview.exists():
            preview_entries.append(("seed", seed_preview))
        for iteration in manifest.get("iterations", []):
            preview_path = resolve_artifact_path(iteration.get("generator_result", {}).get("artifacts", {}).get("preview_path"))
            if preview_path is not None and preview_path.exists():
                preview_entries.append((f"iteration {iteration.get('iteration_index')}", preview_path))
    preview_sheet_path = build_preview_contact_sheet(preview_entries, loop_root / "branch_previews.png")
    manifest["preview_sheet_path"] = str(preview_sheet_path) if preview_sheet_path is not None else None
    manifest["result_summary"] = build_panel_result(manifest, acceptance_rules=acceptance_rules)
    manifest_path = loop_root / "loop_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary_path = loop_root / "summary.md"
    summary_path.write_text(render_summary_markdown(manifest), encoding="utf-8")
    manifest["loop_manifest_path"] = str(manifest_path)
    manifest["summary_path"] = str(summary_path)
    return manifest


def build_panel_result(loop_manifest: dict[str, Any], *, acceptance_rules: dict[str, Any] | None = None) -> dict[str, Any]:
    seed = int(loop_manifest.get("config", {}).get("seed", 0))
    seed_critic = load_json(Path(loop_manifest["seed"]["critic_path"]))
    seed_summary = summarize_critic_scores(seed_critic)
    seed_scores = module_score_map(seed_critic)
    seed_passes = module_pass_map(seed_critic)
    candidates = summarize_checkpoint_candidates(loop_manifest, acceptance_rules=acceptance_rules)
    final_candidate = candidates[-1] if candidates else None
    chosen = final_candidate
    if (acceptance_rules or {}).get("accept_best_iteration"):
        accepted_candidates = [
            item
            for item in candidates
            if item.get("kind") == "iteration" and item.get("acceptance", {}).get("accepted") is True
        ]
        if accepted_candidates:
            chosen = max(
                accepted_candidates,
                key=lambda item: (
                    float(item.get("aggregate_delta", 0.0)),
                    float(item.get("aggregate_score", 0.0) or 0.0),
                    -int(item.get("iteration_index", 0)),
                ),
            )
    if chosen is None:
        chosen = {
            "kind": "seed",
            "label": "seed",
            "iteration_index": 0,
            "stage_id": loop_manifest.get("seed", {}).get("stage_inferred"),
            "aggregate_score": seed_summary.get("aggregate_score"),
            "aggregate_delta": 0.0,
            "failing_modules": seed_summary.get("failing_modules", []),
            "module_scores": seed_scores,
            "module_passes": seed_passes,
            "acceptance": evaluate_acceptance(
                aggregate_delta=0.0,
                seed_scores=seed_scores,
                final_scores=seed_scores,
                seed_passes=seed_passes,
                final_passes=seed_passes,
                rules=acceptance_rules,
            ),
            "generator_result": loop_manifest.get("seed", {}).get("generator_result"),
            "critic_summary": seed_summary,
        }

    final_summary = chosen["critic_summary"]
    final_scores = chosen["module_scores"]
    final_passes = chosen["module_passes"]
    module_ids = sorted(set(seed_scores) | set(final_scores))
    aggregate_delta = float(chosen.get("aggregate_delta", 0.0))
    return {
        "seed": seed,
        "loop_root": loop_manifest.get("loop_root"),
        "summary_path": loop_manifest.get("summary_path"),
        "loop_manifest_path": loop_manifest.get("loop_manifest_path"),
        "seed_stage": loop_manifest.get("seed", {}).get("stage_inferred"),
        "final_stage": chosen.get("stage_id") or loop_manifest.get("seed", {}).get("stage_inferred"),
        "seed_aggregate_score": seed_summary.get("aggregate_score"),
        "final_aggregate_score": final_summary.get("aggregate_score"),
        "aggregate_delta": round(aggregate_delta, 6),
        "seed_failing_modules": seed_summary.get("failing_modules", []),
        "final_failing_modules": final_summary.get("failing_modules", []),
        "module_deltas": {
            module_id: round(float(final_scores.get(module_id, 0.0)) - float(seed_scores.get(module_id, 0.0)), 6)
            for module_id in module_ids
        },
        "seed_module_scores": seed_scores,
        "final_module_scores": final_scores,
        "seed_module_passes": seed_passes,
        "final_module_passes": final_passes,
        "acceptance": dict(chosen.get("acceptance", {})),
        "selected_checkpoint": {
            "kind": chosen.get("kind"),
            "label": chosen.get("label"),
            "iteration_index": chosen.get("iteration_index"),
            "stage_id": chosen.get("stage_id"),
        },
        "candidate_summaries": [
            {
                "kind": item.get("kind"),
                "label": item.get("label"),
                "iteration_index": item.get("iteration_index"),
                "stage_id": item.get("stage_id"),
                "aggregate_delta": item.get("aggregate_delta"),
                "acceptance": item.get("acceptance"),
            }
            for item in candidates
        ],
    }


def build_panel_manifest(
    *,
    args: argparse.Namespace,
    panel_root: Path,
    seeds: list[int],
    loop_manifests: list[dict[str, Any]],
    acceptance_rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    results = [build_panel_result(item, acceptance_rules=acceptance_rules) for item in loop_manifests]
    aggregate_deltas = [float(item["aggregate_delta"]) for item in results]
    module_summary: dict[str, Any] = {}
    for module_id in PANEL_MODULES:
        deltas = [float(item.get("module_deltas", {}).get(module_id, 0.0)) for item in results]
        final_pass_count = sum(1 for item in results if item.get("final_module_passes", {}).get(module_id))
        seed_pass_count = sum(1 for item in results if item.get("seed_module_passes", {}).get(module_id))
        pass_to_fail_count = sum(
            1
            for item in results
            if item.get("seed_module_passes", {}).get(module_id) and not item.get("final_module_passes", {}).get(module_id)
        )
        module_summary[module_id] = {
            "mean_delta": round(statistics.fmean(deltas), 6) if deltas else 0.0,
            "median_delta": round(statistics.median(deltas), 6) if deltas else 0.0,
            "improved_count": sum(1 for delta in deltas if delta > 0.0),
            "final_pass_count": final_pass_count,
            "seed_pass_count": seed_pass_count,
            "pass_to_fail_count": pass_to_fail_count,
        }

    panel_manifest: dict[str, Any] = {
        "protocol_version": "critic-loop-panel/v1",
        "panel_root": str(panel_root),
        "seeds": seeds,
        "acceptance_rules": acceptance_rules or {"configured": False},
        "config": {
            "style_pack": args.style_pack,
            "mode": args.mode,
            "turns": args.turns,
            "chunk_turns": args.chunk_turns,
            "guided_iterations": args.guided_iterations,
            "freeze_strata": args.freeze_strata,
            "branch_id": args.branch_id,
            "critic_set": args.critic_set,
            "gate_mode": args.gate_mode,
            "calibration_profile": args.calibration_profile,
            "preview": args.preview,
        },
        "results": results,
        "aggregate": {
            "run_count": len(results),
            "mean_aggregate_delta": round(statistics.fmean(aggregate_deltas), 6) if aggregate_deltas else 0.0,
            "median_aggregate_delta": round(statistics.median(aggregate_deltas), 6) if aggregate_deltas else 0.0,
            "positive_aggregate_delta_count": sum(1 for delta in aggregate_deltas if delta > 0.0),
            "non_positive_aggregate_delta_count": sum(1 for delta in aggregate_deltas if delta <= 0.0),
            "accepted_count": sum(1 for item in results if item.get("acceptance", {}).get("accepted") is True),
            "rejected_count": sum(1 for item in results if item.get("acceptance", {}).get("accepted") is False),
            "acceptance_rate": round(
                sum(1 for item in results if item.get("acceptance", {}).get("accepted") is True) / max(1, len(results)),
                6,
            ),
            "module_summary": module_summary,
        },
    }
    return panel_manifest


def run_seed_panel(
    *,
    args: argparse.Namespace,
    panel_root: Path,
    critic_exe: str,
    seeds: list[int],
    acceptance_rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    loop_manifests: list[dict[str, Any]] = []
    for seed in seeds:
        seed_root = panel_root / f"seed_{seed:04d}"
        loop_manifests.append(
            run_single_loop(
                args=args,
                loop_root=seed_root,
                critic_exe=critic_exe,
                seed=seed,
                branch_id=f"{args.branch_id}-seed-{seed}",
                acceptance_rules=acceptance_rules,
            )
        )
    panel_manifest = build_panel_manifest(
        args=args,
        panel_root=panel_root,
        seeds=seeds,
        loop_manifests=loop_manifests,
        acceptance_rules=acceptance_rules,
    )
    panel_manifest_path = panel_root / "panel_manifest.json"
    panel_manifest_path.write_text(json.dumps(panel_manifest, indent=2), encoding="utf-8")
    panel_summary_path = panel_root / "panel_summary.md"
    panel_summary_path.write_text(render_panel_summary_markdown(panel_manifest), encoding="utf-8")
    panel_manifest["panel_manifest_path"] = str(panel_manifest_path)
    panel_manifest["panel_summary_path"] = str(panel_summary_path)
    return panel_manifest


def main() -> None:
    args = parse_args()
    seeds = parse_seed_values(args)
    acceptance_rules = build_acceptance_rules(args)
    root = args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    root.mkdir(parents=True, exist_ok=True)
    critic_exe = resolve_critic_executable(args.critic_exe)

    if len(seeds) == 1:
        manifest = run_single_loop(
            args=args,
            loop_root=root,
            critic_exe=critic_exe,
            seed=seeds[0],
            branch_id=args.branch_id,
            acceptance_rules=acceptance_rules,
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": "single-seed",
                    "seed": seeds[0],
                    "loop_manifest_path": manifest.get("loop_manifest_path"),
                    "summary_path": manifest.get("summary_path"),
                    "accepted": manifest.get("result_summary", {}).get("acceptance", {}).get("accepted"),
                    "loop_root": str(root),
                },
                indent=2,
            )
        )
        return

    panel_manifest = run_seed_panel(
        args=args,
        panel_root=root,
        critic_exe=critic_exe,
        seeds=seeds,
        acceptance_rules=acceptance_rules,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "mode": "multi-seed",
                "seeds": seeds,
                "panel_manifest_path": panel_manifest.get("panel_manifest_path"),
                "panel_summary_path": panel_manifest.get("panel_summary_path"),
                "accepted_count": panel_manifest.get("aggregate", {}).get("accepted_count"),
                "rejected_count": panel_manifest.get("aggregate", {}).get("rejected_count"),
                "panel_root": str(root),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
