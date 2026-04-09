# Generator-Critic Contracts

This document defines the preferred integration boundary between this painting
engine and external evaluators or orchestration harnesses such as
`artcritic-core`.

The intent is to preserve maximum flexibility:

- this repo stays focused on generation, rendering, and artifact emission
- critic apps stay focused on evaluation and guidance production
- harnesses own multi-step orchestration, branching, and stopping decisions

## Design Principles

- Prefer external orchestration over in-process orchestration.
- Prefer stable JSON contracts over implicit Python coupling.
- Treat critic guidance as advisory constraints, not literal drawing commands.
- Keep interactive UI workflows compatible with headless workflows.
- Allow multiple harness styles: human-in-the-loop, batch search, evolutionary
  search, beam search, self-play, or critic-gated iteration.

## Reading Order For Integrators

If you are building a new harness or agentic orchestration layer, the quickest
way to get oriented is:

1. `PAINTING_ENGINE.md`
   - runnable surfaces, artifacts, and operator workflows
2. `docs/schemas/generator_run_result.schema.json`
   - compact full-run result contract
3. `docs/schemas/generator_guidance.schema.json`
   - generator-side guidance payload shape
4. `docs/schemas/generator_chunk_request.schema.json`
   and `docs/schemas/generator_chunk_result.schema.json`
   - bounded continuation and branch execution contracts
5. `docs/generator-control-vocabulary.md`
   - the steering layer between critic outputs and module behavior

That sequence keeps new work focused on stable contracts rather than UI internals.

## Current State

This repo currently exposes:

- CLI generation through `run_painting.py`
- live monitor HTTP/WebSocket orchestration through `painting_engine/live_monitor.py`
- a custom `ArnheimAdapter` in `painting_engine/arnheim_adapter.py`

At this point the generator is feature-complete with respect to the planned
first wave of module families. External harness work should therefore assume:

- the family surface is broad enough for real comparative search
- the main open work is not “missing modules,” but search quality, branch
  policy, macro-composition control, and cross-seed robustness
- new orchestration should be built against contracts that can survive family
  growth, not against any single pack’s quirks

The current `ArnheimAdapter` is a useful local seam, but it is not the desired
long-term primary contract. It currently talks to stage orchestration endpoints
such as:

- `POST /orchestrator/critic-bundle`
- `POST /orchestrator/stage-select`

The preferred generator-facing critic surface, per
`artcritic-core/docs/api-cli-protocols.md`, is:

- CLI `evaluate-integration`
- `POST /integrations/evaluate`
- `POST /integrations/evaluate-image`

## Recommended Integration Levels

### Level 1: Post-run Evaluation

Flow:

1. generator completes a run
2. harness sends output image and/or metrics to critic
3. harness stores scores, guidance, and branch ranking

Best for:

- large batch generation
- branch ranking
- archive and replay
- zero coupling during active generation

### Level 2: Chunked Evaluation

Flow:

1. generator runs for a bounded chunk of turns
2. harness evaluates current image/metrics
3. harness decides whether to continue, fork, stop, or inject guidance

Best for:

- autonomous improvement loops
- branch-and-compare workflows
- stable, inspectable development history

This is the recommended baseline for future automation work.

Current implementation note:

- bounded chunk execution is supported as a contract surface
- resumable continuation from prior `session.json` artifacts is now supported
- continuation restores prior committed strokes and turn history, then appends new turns
- optional `freeze_strata` lets the harness preserve early strata while regenerating later ones
- the local harness can optionally accept the best guided checkpoint in a branch instead of only the last iteration, which fits variational search better than forced linear refinement

### Level 3: In-run Advisory Evaluation

Flow:

1. generator requests periodic critic feedback during a live run
2. critic returns guidance actions
3. generator adjusts proposal weighting or control parameters

Best for:

- live assisted sessions
- experimental high-reactivity workflows

This should remain optional because it increases runtime coupling and latency
dependence.

## Canonical Contracts In This Repo

These schemas are the stable boundary the generator expects external harnesses
to build against:

## Best next stages for harness and automation work

Given the current generator baseline, the highest-value next stages are:

1. macro-composition-aware orchestration
   - branch on region plans, zone roles, and stratum policies rather than only
     scalar score deltas
2. multi-objective branch search
   - explicitly trade off `01-balance`, `02-shape`, `03-form`, and `05-space`
     instead of relying on aggregate score alone
3. stronger artifact packaging
   - richer branch manifests, selected-preview sheets, and compact critic
     summaries for downstream agents

The following schemas define the recommended generator-side boundary:

- `docs/schemas/generator_run_result.schema.json`
- `docs/schemas/generator_guidance.schema.json`
- `docs/schemas/generator_chunk_request.schema.json`
- `docs/schemas/generator_chunk_result.schema.json`
- `docs/schemas/metrics_bundle.schema.json`

## Canonical Metrics Bundle

The generator now emits a canonical `metrics_bundle.json` artifact for both CLI
and live-monitor runs unless explicitly disabled.

Baseline properties:

- top-level `metrics_by_module` for direct critic ingestion
- generator-side provenance (`run_id`, `branch_id`, `execution_mode`,
  `style_pack`, `chunk_index`)
- compact canvas and run summary
- aggregated module stats from the generator scheduler
- explicit supported vs pending Arnheim module ids

Current implementation scope:

- populated modules: `01-balance`, `02-shape`, `03-form`, `04-growth`, `05-space`, `08-movement`, `09-dynamics`, `10-expression`
- pending modules: `06-light`, `07-color`

This is intentionally useful now without pretending to be complete. The bundle
is valid input for `artcritic-core evaluate-integration --metrics-path ...`
and gives the harness a stable artifact to archive and compare across branches.

## Mapping Critic Guidance To Generator Controls

Critic outputs should be translated into generator directives, not applied
directly as low-level geometry instructions.

Recommended mappings:

- critic `stage_id` -> engine phase emphasis or phase scheduling bias
- critic `module_scores` -> agent/module weighting adjustments
- critic `guidance_actions` -> structured generator directives
- critic gate or aggregate score -> harness branching decisions

Examples:

- `add_counterweight` -> increase structural proposals in underweighted regions
- `simplify_contour` -> reduce contour density or contour complexity bias
- `increase_diagonal_stress` -> favor attractor/disruptor energy-producing modules
- `add_anchor` -> prioritize anchor-forming modules near sparse zones

## Guidance Philosophy

Guidance should remain declarative. It should describe:

- what to emphasize or suppress
- where to do it
- how strongly to bias behavior
- how long the guidance should remain active

Guidance should not describe:

- exact stroke coordinates
- explicit polyline geometry
- module implementation internals

Current generator-side guidance support includes:

- parameter shifts
- module weight overrides
- phase biasing across `seed`, `grow`, `disrupt`, and `resolve`
- mid-level `control_targets` that active modules can sample locally
- regional directives that bias proposal selection and evaluation
- action-derived regional directives based on current canvas state
- critic action mapping into generator controls
- zone-targeted regional directives when territorial zoning is enabled

Current action interpretation is layered:

- exact action ids when generator-side mappings exist
- critic `action_family` defaults when an exact action is unknown or partial
- critic `target_module` emphasis so regional and control effects can stay tied to the source critic signal

Current generator-side responsiveness is uneven but improving:

- the `hybrid-v1`, `territorial-v1`, `scalar-v1`, `accretion-v1`, `phyllotaxis-v1`, `advection-v1`, `transitions-v1`, `network-v1`, and `triad-v1` families have the broadest direct
  local control-vocabulary response
- the `classic` pack now also has direct local control response in
  `StructureAgent` and `GestureAgent`, rather than relying only on module
  weighting, phase bias, and proposal scoring
- territorial runs now emit zone summaries in run results and metrics bundles,
  giving external harnesses a macro-composition surface to inspect or vary
- `scalar-v1` extends that territorial surface with `field_contour`, so critic
  actions aimed at `02-shape`, `03-form`, and `05-space` can bias contour
  density, separation, and zone-local edge structure directly
- `accretion-v1` extends that same territorial surface with `eden` and `dla`,
  so critic actions aimed at `01-balance`, `02-shape`, `03-form`, and
  `04-growth` can steer compact massing differently from sparse branching
  accretion
- `phyllotaxis-v1` extends it with `phyllotaxis`, so critic actions aimed at
  `01-balance`, `02-shape`, `03-form`, and `05-space` can steer anchor motifs
  and counterweights as distinct compositional structures
- `advection-v1` extends it with `flow_advection`, so critic actions aimed at
  `08-movement`, `09-dynamics`, `10-expression`, and zone-local layout repair
  can steer actual vector-field routing instead of only reweighting gestural
  stroke families
- `transitions-v1` extends it with `transition_field`, so critic actions aimed
  at `04-growth`, `05-space`, `08-movement`, `09-dynamics`, and
  event-like layout/depth-form repair can steer territory-local transition
  fronts and state-boundary behavior rather than only reweighting contour or
  motion families

Current non-goals:

- destructive editing of existing strokes
- exact geometric rewrite of prior marks
- true multi-layer render compositing

Instead, the generator now uses lightweight logical stroke strata such as
`scaffold`, `form`, `field`, `gesture`, and `disruption`. These are intended as
semantic handles for guidance and branch variation rather than as visual layers.

## Recommended Harness Development Path

For future agentic experimentation, the most reliable sequence is:

1. launch a bounded run or chunk through `run_painting.py`
2. collect `--json-summary`, `session.json`, and `metrics_bundle.json`
3. evaluate with `artcritic-core`
4. normalize critic outputs into `generator_guidance`
5. continue or fork via `--resume-from` plus optional `freeze_strata`
6. compare branches with explicit acceptance rules across at least 4 seeds for any tuning or acceptance decision

This lets a harness evolve from simple single-run evaluation to multi-branch,
critic-gated search without changing the generator-side contract.

## Harness Responsibilities

The external harness is responsible for:

- deciding when to call the critic
- choosing image-driven vs metrics-driven evaluation
- selecting or rejecting branches
- deciding when to stop or fork
- replaying runs from prior state or seed
- combining multiple critic systems if desired

This repo now also includes a local reference harness at
`scripts/run_critic_loop.py`.
It is intentionally a convenience runner for validating the contracts here,
not the canonical long-term orchestrator. It is useful for:

- smoke-testing the full generate -> critique -> regenerate path
- capturing critic responses and normalized guidance payloads side-by-side
- validating stage inference when bundle evaluations omit `stage_id`
- supplementing primary critic actions with edits from other failing modules when needed
- checking whether a new guidance-mapping change actually improves critic scores
- checking for seed over-fitting by running multi-seed panels with aggregate pass/regression summaries
- applying explicit acceptance rules such as module floors, minimum deltas, required passes, and max-new-failure limits

For this repo's current workflow, a 4-seed panel is the minimum acceptable validation pass for generator or guidance tuning. Smaller runs are still useful as smoke tests, but they should not be used to declare a new baseline.

## Generator Responsibilities

This repo should provide:

- stable run inputs
- stable run outputs
- reproducible artifact paths
- immutable per-turn history
- reconstructible stroke state in session artifacts
- resumable continuation from prior session artifacts
- optional guidance input without assuming one orchestrator

## Near-Term Implementation Direction

The next generator-side steps should be:

1. deepen critic-to-guidance mappings so more Arnheim actions have spatially meaningful generator effects
2. make continuation richer than stroke replay by preserving more internal simulation state over time
3. let harnesses selectively fork by stratum, stage, or region rather than only by whole-session continuation

The current custom `ArnheimAdapter` can remain as an experimental adapter, but
future harness work should prefer the explicit contracts above.
