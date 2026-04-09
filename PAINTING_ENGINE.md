# Turn-Based Morphogenic Painting Engine

This scaffold adds a Python self-play system for generating open-ended painting gestures and exporting GRBL-friendly G-code.

It also includes:

- a WebSocket integration client for your GRBL plotter server protocol (`/ws`)
- a live browser monitor that shows the composition as strokes are committed and streamed

## Baseline status

The current baseline is suitable for three working modes:

- interactive local generation through the CLI
- browser-supervised live runs through the monitor app
- headless orchestration through JSON CLI output plus monitor HTTP APIs

For reproducible run analysis, session metadata now uses `history_version: 3`, meaning per-turn aggregates are stored as immutable snapshots and sessions also carry reconstructible stroke archives for branch continuation.

The engine is also now feature-complete with respect to the planned first wave
of generation families. The current repo contains a working baseline for:

- classic / triad / network / hybrid core packs
- territorial zoning
- scalar contour generation
- Eden / DLA accretion
- phyllotaxis / motif-anchor generation
- flow advection
- transition-front / CA-BZ-inspired region dynamics

The next phase of work is no longer “add the missing family.” It is:

1. deepen the newer families so they survive fresh-seed critic panels more
   consistently
2. add stronger macro-composition planning and stratum-targeted revision
3. improve multi-objective critic-guided branch search and automation packaging

## Choose Your Interface

If you are building or testing locally, start with the smallest useful surface:

- CLI (`run_painting.py`)
  - best for deterministic runs, chunk execution, continuation, JSON results, and artifact emission
- Live monitor (`run_live_monitor.py`)
  - best for visually supervising growth, testing continuation, watching telemetry, and optionally streaming to the plotter
- Local critic harness (`scripts/run_critic_loop.py`)
  - best for generate -> critique -> regenerate loops, multi-seed panels, and acceptance-gated experiments
- External harness against documented contracts
  - best for long-term automation, branching search, or agentic orchestration outside this repo

A good default progression for a new contributor is:

1. run one CLI session
2. inspect `session.json`, `metrics_bundle.json`, and optional `preview.png`
3. run the live monitor once to understand state, continuation, and operator controls
4. use `scripts/run_critic_loop.py` for local iteration
5. build external automation against the JSON schemas rather than the UI

If you are approaching this repo specifically as a generator node for a larger
agentic system, the recommended practical sequence is:

1. validate a style pack through `run_painting.py`
2. inspect `session.json` and `metrics_bundle.json`
3. test continuation and zone behavior in `run_live_monitor.py`
4. prototype branch logic in `scripts/run_critic_loop.py`
5. move orchestration into an external harness built on the documented schemas

## Core idea

- The canvas is continuous (`1 px = 1 mm`) and defaults to `2500 x 2500 mm`.
- Style packs define which agents propose strokes each turn.
  - `classic`: structure + gesture + disruptor
  - `triad-v1`: venation + rd_contour + attractor
  - `network-v1`: differential + physarum + attractor
  - `hybrid-v1`: venation + differential + rd_contour + physarum + attractor + disruptor
  - `territorial-v1`: hybrid ecology with Voronoi / Lloyd territorial zoning enabled by default
  - `scalar-v1`: structure + venation + differential + field_contour + physarum + gesture, with territorial zoning enabled by default
  - `accretion-v1`: structure + eden + field_contour + physarum + dla + disruptor, with territorial zoning enabled by default
  - `phyllotaxis-v1`: structure + phyllotaxis + venation + field_contour + gesture + disruptor, with territorial zoning enabled by default
  - `advection-v1`: structure + flow_advection + field_contour + physarum + gesture + disruptor, with territorial zoning enabled by default
  - `transitions-v1`: structure + transition_field + field_contour + flow_advection + physarum + disruptor, with territorial zoning enabled by default
- Agent roles:
  - `structure` (`order` faction): smooth, growth-like trajectories.
  - `disruptor` (`chaos` faction): cross-grain interruptions.
  - `gesture` (`neutral` faction): expressive flow-field gestures.
  - `venation` (`order` faction): branching growth lines with anchor-aware roots, pruning, and closure behavior; resumed branches now bias toward local revision instead of fresh underdrawing.
  - `rd_contour` (`neutral` faction): contour paths extracted from an evolving reaction-diffusion field.
  - `field_contour` (`order` faction): contour paths traced through composite scalar fields built from coverage, tension, influence, and territory-role structure.
  - `flow_advection` (`neutral` faction): streamline tracing through territory-aware vector fields built from orientation, tension curl, guidance energy, and zone-role routing.
  - `transition_field` (`neutral` faction): excitable transition-front tracing through territory-aware activator/recovery fields, inspired by CA/BZ region-state dynamics and tuned for critic-guided form, growth, and dynamics repair.
  - `eden` (`order` faction): compact boundary accretion that grows anchored mass and silhouette structure inside territory-aware seed and boundary regions.
  - `phyllotaxis` (`order` faction): golden-angle motif anchors that reinforce balance, counterweight, and local scaffold structure around territorial anchor sites.
  - `attractor` (`chaos` faction): long sweeps derived from strange-attractor dynamics.
  - `differential` (`order` faction): chain relaxation with open/closed chains, growth pressure, and buckling-aware emission.
  - `physarum` (`neutral` faction): trail-network strokes from slime-mold-inspired walkers with source fields, conductivity, and consolidation.
  - `dla` (`chaos` faction): branching walker accretion that sticks to a growing cluster and responds to conduit/tension territory structure.
- Non-`classic` style packs use turn phases: `seed -> grow -> disrupt -> resolve`.
- Territorial runs can add a zone map on top of any pack through `zone_count`, `zone_relax_iterations`, and `zone_blend`; `territorial-v1` turns this on automatically.
- `scalar-v1` also enables territorial zoning by default and is intended as the first zone-native contour family for critic-guided shape/form/space work.
- `accretion-v1` also enables territorial zoning by default and is intended as the first zone-native massing/accretion family for critic-guided shape/form/growth work.
- `phyllotaxis-v1` also enables territorial zoning by default and is intended as the first zone-native motif/anchor family for critic-guided balance/shape/form work.
- `advection-v1` also enables territorial zoning by default and is intended as the first zone-native movement/dynamics family for critic-guided motion, counterflow, and directional coherence work.
- `transitions-v1` also enables territorial zoning by default and is intended as the first zone-native region-transition family for critic-guided growth, movement, and event-like front behavior.
- In `adversarial` mode, turns alternate `order` and `chaos` like self-play.
- A referee score blends faction utility with a global `order_chaos_bias`.
- Scheduler supports clustered commits per turn, so one agent can place multi-stroke local sequences when warranted.
- Committed strokes are exported as polylines in GRBL G-code.

## Files

- `painting_engine/state.py`: canvas fields, influence board, stroke application
- `painting_engine/agents/`: agent modules
- `painting_engine/evaluator.py`: scoring/referee logic
- `painting_engine/scheduler.py`: turn loop and move selection
- `painting_engine/gcode.py`: stroke ordering and G-code export
- `painting_engine/streaming.py`: remote streaming command builder (`M3 S1` / `M5`, no explicit Z)
- `painting_engine/plotter_ws.py`: GRBL plotter server WebSocket client
- `painting_engine/randomness.py`: local + entropy-hub-backed RNG providers with fallback
- `painting_engine/feedback.py`: optional image-feedback controller (`none` / `directory`)
- `painting_engine/style_packs.py`: style-pack construction + phase schedule
- `painting_engine/live_monitor.py`: live browser UI backend + run orchestrator
- `painting_engine/arnheim_adapter.py`: experimental local Arnheim-side adapter
- `painting_engine/critic_metrics.py`: shared critic-ready metric bundle builder
- `run_painting.py`: CLI entrypoint
- `run_live_monitor.py`: launch browser monitor app
- `COMPOSITION_BACKLOG.md`: queued composition directions + critic roadmap
- `docs/generator-critic-contracts.md`: preferred external orchestration contracts
- `docs/generator-control-vocabulary.md`: mid-level controls between critic guidance and module behavior
- `docs/schemas/`: draft JSON schemas for run results, guidance, metrics bundles, and chunked execution

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 run_painting.py --turns 120 --mode adversarial --order-chaos-bias 0.52 --style-pack triad-v1
```

Outputs are written to `output/<timestamp>/`:

- `painting.gcode`
- `session.json`
- `preview.png` (if Pillow is installed and preview is enabled)
- `paths_bundle.json` (critic-ready path/stroke payload for shared-vision evaluation)
- `metrics_bundle.json` (critic-ready metrics payload by module)

For automation-friendly CLI runs:

```bash
python3 run_painting.py --turns 120 --style-pack hybrid-v1 --json-summary
```

This prints a machine-readable JSON summary to stdout with paths, coverage, stroke count, RNG/feedback info, aggregated module statistics, continuation provenance, and territory summaries when zoning is enabled.

Territorial CLI example:

```bash
python3 run_painting.py \
  --style-pack territorial-v1 \
  --turns 120 \
  --json-summary
```

Optional zoning flags for any pack:

- `--zone-count`
- `--zone-relax-iterations`
- `--zone-blend`

The JSON payload is intended as the contract for external harnesses that want to launch a run and collect a compact result without scraping human-readable stdout.

By default the CLI writes both `paths_bundle.json` and `metrics_bundle.json`. The standardized critic path is `paths_bundle.json`, which can be handed directly to `artcritic-core evaluate-integration --paths-path ...`.

Generator guidance can be injected on the CLI:

```bash
python3 run_painting.py \
  --turns 24 \
  --style-pack hybrid-v1 \
  --guidance-path /path/to/generator_guidance.json \
  --json-summary
```

The current guidance layer can:

- apply parameter shifts (`order_chaos_bias`, proposals, commits)
- bias module weights for the next chunk/run
- bias phase intensity (`seed`, `grow`, `disrupt`, `resolve`)
- resolve mid-level `control_targets` such as density, anchoring, overlap, scale, and gesture energy
- apply regional directives that affect seed selection and proposal scoring
- derive extra regional directives from critic actions using current canvas state
- bias Eden/DLA differently during `depth-form`, `balance`, and `growth` correction so compact massing and sparse branching can respond differently to the same critic bundle
- bias motif-anchor behavior differently during `layout`, `balance`, and `framing` correction so phyllotactic anchors can respond as true compositional landmarks rather than decorative detail
- record `guidance_applied` in compact results and `session.json`

Chunked execution baseline:

```bash
python3 run_painting.py \
  --chunk-turns 24 \
  --chunk-index 0 \
  --run-id branch-a-000 \
  --parent-run-id seed-a \
  --branch-id branch-a \
  --json-summary
```

This emits a `generator_chunk_result` payload for bounded-turn execution.

Branch continuation baseline:

```bash
python3 run_painting.py \
  --turns 24 \
  --resume-from output/20260313-232012/session.json \
  --freeze-strata scaffold,form \
  --branch-id branch-a \
  --json-summary
```

This restores prior committed strokes from `session.json`, continues turn numbering from the restored run, and optionally freezes named strata so new marks only develop in the remaining strata.

Local end-to-end critic loop:

```bash
python3 scripts/run_critic_loop.py \
  --style-pack hybrid-v1 \
  --seed 81 \
  --turns 10 \
  --chunk-turns 8 \
  --guided-iterations 1 \
  --freeze-strata scaffold
```

This script is a local validation harness for the current contracts. It:

- runs an initial seed generation pass
- evaluates the resulting `paths_bundle.json` with `artcritic-core evaluate-integration`
- normalizes the critic response into `generator_guidance`
- resumes the session as a branch with optional frozen strata
- re-evaluates the guided branch and writes comparison JSON artifacts

Each harness run writes a timestamped loop folder containing:

- raw generator results
- raw critic responses
- normalized guidance payloads
- per-iteration comparison summaries
- a human-readable `summary.md`
- preview PNGs for the seed and guided branches by default
- a `branch_previews.png` contact sheet when previews are available
- a `loop_manifest.json` index for the whole run

The harness also infers a stage like `depth-form` when the critic returns a bundle-level response without an explicit `stage_id`, using the returned action targets and failing modules as hints.
When the critic only returns primary actions for one failing module, the harness also supplements guidance with suggested edits from other still-failing modules so issues like persistent `02-shape` failures can still influence the next branch.

Multi-seed critic panel:

```bash
python3 scripts/run_critic_loop.py \
  --style-pack hybrid-v1 \
  --seeds 17,29,53,81 \
  --turns 10 \
  --chunk-turns 8 \
  --guided-iterations 1 \
  --freeze-strata scaffold \
  --no-preview
```

When more than one seed is provided, the harness writes one loop folder per seed plus:

- `panel_manifest.json`: aggregate JSON across the seed panel
- `panel_summary.md`: mean/median aggregate deltas, module deltas, pass counts, regressions, and per-seed results

This is the preferred way to test whether a guidance or module change is robust rather than over-fit to one seeded path.
For tuning and acceptance work, treat 4 seeds as the minimum panel size. Two-seed checks are fine for quick smoke tests, but they are not enough to judge whether a new guidance mapping or module behavior is general.

Territorial zoning baseline:

- zone maps are generated over the influence-board grid via Voronoi assignment plus Lloyd relaxation
- zone roles such as `anchor`, `reserve`, `field`, `form`, `counterweight`, `tension`, and `conduit` bias controls and module selection
- critic-generated regional directives target exact `zone_id` regions when territories are available

Acceptance rules can also be layered onto single-seed or multi-seed runs so the harness can judge variants automatically:

```bash
python3 scripts/run_critic_loop.py \
  --style-pack hybrid-v1 \
  --seeds 17,29,53,81 \
  --turns 10 \
  --chunk-turns 8 \
  --guided-iterations 1 \
  --freeze-strata scaffold \
  --no-preview \
  --accept-module-floor 01-balance:2.0 \
  --accept-module-delta-floor 02-shape:-0.05 \
  --accept-module-delta-floor 03-form:0.02 \
  --accept-max-new-failures 0 \
  --accept-best-iteration
```

Supported rule types:

- `--accept-min-aggregate-delta`: require a minimum final aggregate improvement
- `--accept-module-floor MODULE:SCORE`: require a final module score floor
- `--accept-module-delta-floor MODULE:DELTA`: require a minimum final-minus-seed module delta
- `--accept-require-pass MODULE`: require a module to gate-pass at the end
- `--accept-max-new-failures N`: cap how many modules may regress from pass to fail
- `--accept-best-iteration`: choose the best accepted guided checkpoint in a branch instead of forcing the last iteration to be the winner

When configured, both `summary.md` and `panel_summary.md` report acceptance results and per-check outcomes. With `--accept-best-iteration`, the harness also records which guided checkpoint was selected for acceptance and aggregate reporting.
The current tuning workflow should be: make the change, run a quick smoke test if needed, then validate on a 4-seed acceptance panel before treating it as a new baseline.

If you need to skip bundle generation for a particular run:

```bash
python3 run_painting.py --turns 40 --no-metrics-bundle
```

## GRBL plotter integration

The remote streaming path follows your server conventions:

- uses `M3 S1` for brush down and `M5` for brush up
- does not emit explicit Z words in remote mode (server owns dynamic Z / templates)
- sends `G21 G90 G54` init commands
- streams to WebSocket endpoint `/ws` using:
  - `{"type":"toggle_remote_mode","enabled":true}`
  - `{"type":"external_command","command":"..."}`
- throttles command enqueueing based on `external_queue_size` from `status` messages

## Entropy Hub RNG integration

Randomness can be sourced from your studio entropy server (`/latest`) with automatic fallback.

CLI knobs:

- `--rng-source local|entropy-auto|entropy-only`
- `--entropy-latest-url http://192.168.1.194:8080/latest`
- `--entropy-timeout 0.8`
- `--entropy-refresh-draws 96`

Recommended in studio:

```bash
python3 run_painting.py \\
  --rng-source entropy-auto \\
  --entropy-latest-url http://192.168.1.194:8080/latest
```

`entropy-auto` behavior:

- if hub is reachable, entropy data is mixed into the generator state periodically
- if hub is unavailable, generation continues with local fallback (recorded in metadata)

## Live monitor UI

Run:

```bash
python3 run_live_monitor.py --host 127.0.0.1 --port 8765
```

Open:

- `http://127.0.0.1:8765`

From the UI you can:

- run adversarial/collaborative sessions
- draw the evolving composition in real time
- clear/reset the current session state before or between runs
- monitor heartbeat/runtime telemetry (`elapsed`, `eta`, event age, heartbeats)
- inspect module usage per turn (proposals/commits by module plus totals)
- resume from a prior `session.json` and freeze strata for branch variation
- inspect active continuation provenance, guidance summary, and stratum totals
- optionally stream each committed stroke to your plotter server
- monitor remote mode, queue depth, GRBL state, and position/status updates
- choose RNG source (`local`, `entropy-auto`, `entropy-only`) and entropy endpoint
- enable optional feedback mode (`none`, `directory`)
- observe optional Arnheim-side analysis events when configured

Headless polling/API endpoints:

- `GET /api/health`: compact run status
- `GET /api/snapshot`: full orchestrator snapshot, including strokes and telemetry
- `GET /api/last_completed`: most recent completed-run summary
- `POST /api/start`: start a run from JSON payload, returns current snapshot
- `POST /api/run_chunk`: start a bounded chunk run from JSON payload
- `POST /api/stop`: stop active run
- `POST /api/clear`: clear idle state/history from the live monitor

Live monitor requests also accept `emit_metrics_bundle` (default `true`). Completed live runs write both `paths_bundle.json` and `metrics_bundle.json` beside `session.json`, `painting.gcode`, and `preview.png`.

Live requests may also include:

- `guidance`: object matching `docs/schemas/generator_guidance.schema.json`
- `resume_from`: path to a prior `session.json`
- `freeze_strata`: comma-separated string or string array of strata to preserve without further growth

Session metadata now includes `history_version: 3`, which indicates per-turn history fields are frozen snapshots and stroke archives are available for continuation.

This gives us a stable baseline for autonomous-improvement harnesses:

- launch runs from the CLI or API
- poll `/api/snapshot` during execution if needed
- collect `/api/last_completed` or CLI `--json-summary` at the end
- inspect `session.json` for full per-turn evolution

## Artifact Model

Fresh contributors usually need to know which files matter without opening the source first. The main artifacts are:

- `session.json`
  - canonical run history and continuation source
  - includes immutable per-turn snapshots, stroke archives, run provenance, guidance applied, and execution metadata
- `painting.gcode`
  - final machine path output for the plotter pipeline
- `preview.png`
  - optional rendered preview of the current run or branch
- `metrics_bundle.json`
  - critic-ready metrics payload for `artcritic-core` and external evaluators
- CLI `--json-summary` stdout
  - compact machine-readable result for harnesses that do not want to parse `session.json`
- `loop_manifest.json` / `panel_manifest.json`
  - higher-level harness outputs from `scripts/run_critic_loop.py` for branch comparison and multi-seed evaluation

## API Examples

Minimal supervised run from an external process:

```bash
curl -X POST http://127.0.0.1:8765/api/start \
  -H 'Content-Type: application/json' \
  -d @- <<'JSON'
{
  "turns": 24,
  "style_pack": "hybrid-v1",
  "mode": "adversarial",
  "order_chaos_bias": 0.52,
  "emit_metrics_bundle": true
}
JSON
```

Chunked continuation with frozen strata and external guidance:

```bash
curl -X POST http://127.0.0.1:8765/api/run_chunk \
  -H 'Content-Type: application/json' \
  -d @- <<'JSON'
{
  "chunk_turns": 8,
  "style_pack": "hybrid-v1",
  "resume_from": "/absolute/path/to/session.json",
  "freeze_strata": ["scaffold"],
  "guidance": {
    "protocol_version": "generator-guidance/v1",
    "guidance_type": "generator_guidance",
    "guidance_id": "example-guidance",
    "mode": "advisory",
    "control_targets": {
      "continuity": 0.4,
      "openness": 0.2
    }
  }
}
JSON
```

For robust automation, prefer the CLI JSON result and schema docs for final artifact contracts, and use the live monitor HTTP API when you need a running process with preview and operator visibility.

## Critic integration direction

The preferred long-term integration path is documented in:

- `docs/generator-critic-contracts.md`

Short version:

- keep this repo as the generator
- keep `artcritic-core` as the evaluator/guidance producer
- keep the multi-step generate-critique-regenerate loop in an external harness

Current metrics bundle baseline:

- emits `metrics_by_module` in a critic-ready top-level envelope
- currently populates `01-balance`, `02-shape`, `03-form`, `04-growth`, `05-space`, `08-movement`, `09-dynamics`, and `10-expression`
- explicitly leaves `06-light` and `07-color` pending until the generator has a more meaningful light/chroma model

The current `ArnheimAdapter` remains useful for experiments, but future harness work should prefer the explicit generator result, guidance, and chunking contracts in `docs/schemas/`.

## Logical Strata

Strokes now carry lightweight logical strata rather than heavyweight visual layers.

Current default mapping:

- `scaffold`: `structure`, `venation` during `seed`
- `form`: `differential`, `rd_contour`, and `venation` during `grow`, `disrupt`, and `resolve`
- `field`: `physarum`
- `gesture`: `gesture`
- `disruption`: `attractor`, `disruptor`

These strata are semantic tags for guidance, history, and later branch variation. They do not change rendering or plotting order by themselves.

They now also support branch-continuation workflows where earlier strata can be restored and frozen while later strata continue to develop.

## Territorial Zoning

When zoning is enabled, the engine builds a coarse Voronoi / Lloyd partition over the canvas and assigns each territory a compositional role.

Current role library:

- `anchor`
- `counterweight`
- `form`
- `field`
- `reserve`
- `tension`
- `conduit`

Each territory carries:

- a bounding region and centroid
- role-level `control_targets`
- role-level `module_weight_overrides`
- a `permeability` hint for future macro-composition work

These zones influence:

- seed selection
- local control sampling
- proposal scoring
- critic materialization through zone-targeted `regional_directives`

The live monitor can now visualize these territories directly on the preview canvas with:

- dashed role-colored zone overlays
- per-zone labels
- a sidebar territory panel showing role, permeability, and live coverage estimates
- a `show zones` toggle for comparing the raw drawing against the territorial structure

## Generator Controls

The engine now has a mid-level control vocabulary between critic guidance and module internals.

Current controls:

- `density`
- `openness`
- `anchoring`
- `branching`
- `continuity`
- `overlap`
- `directional_stress`
- `scale`
- `gesture_energy`

These controls are resolved from critic guidance and then sampled locally by active modules. The current implementation now supports direct local control response in both the `classic` and `hybrid-v1` families, with the newer morphogenic packs still offering the richest steering surface.

Current strongest direct responses:

- `structure`: `anchoring`, `continuity`, `openness`, `scale`
- `gesture`: `gesture_energy`, `directional_stress`, `continuity`, `scale`
- `venation`: `anchoring`, `branching`, `continuity`, `scale`
- `differential`: `continuity`, `overlap`, `scale`, `branching`
- `rd_contour`: `continuity`, `openness`, `overlap`, `directional_stress`
- `physarum`: `density`, `gesture_energy`, `scale`, `overlap`
- `attractor`: `directional_stress`, `gesture_energy`, `scale`, `continuity`
- `disruptor`: `directional_stress`, `gesture_energy`, `openness`, `scale`

## Image feedback stub (hardware-agnostic)

A first feedback framework is included and optional:

- `none`: disabled
- `directory`: reads the newest image from a directory each N turns and blends an attention map into tension

This is camera-agnostic: any process that drops frames into a folder can drive feedback (USB cam app, phone sync, capture daemon, etc.).

CLI knobs:

- `--feedback-mode none|directory`
- `--feedback-dir ./feedback_frames`
- `--feedback-every-turns 8`
- `--feedback-strength 0.22`

Example:

```bash
python3 run_painting.py \\
  --feedback-mode directory \\
  --feedback-dir /path/to/captured/frames \\
  --feedback-every-turns 4 \\
  --feedback-strength 0.3
```

Suggested workflow with your machine:

1. Start your GRBL plotter server first.
2. In the monitor UI, enable `Stream to plotter` and set plotter WS URL.
3. Keep brush abstraction in generated commands (`M3 S1` / `M5`) and let server-side heightmap/template logic manage Z behavior.

## Recommended first tuning knobs

- `--order-chaos-bias` (`0.0` orderly to `1.0` chaotic)
- `--style-pack` (`classic`, `triad-v1`, `network-v1`, `hybrid-v1`, `territorial-v1`, `scalar-v1`, `accretion-v1`, `phyllotaxis-v1`, `advection-v1`, `transitions-v1`)
- `--proposals-per-agent`
- `--commits-per-turn`
- `--brush-width-mm`
- `--turns`

## Hardware notes

- Brush lift/plunge and feed rates are controlled in `run_painting.py` args and `painting_engine/config.py` (`GCodeConfig`).
- Y-axis inversion is enabled by default for top-left image coordinates to bottom-left machine coordinates. Disable with `--no-invert-y`.
- Use conservative rates first and verify dry-runs before loading paint.
