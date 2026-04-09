# Generator Control Vocabulary

This document defines the mid-level generator controls that sit between
critic guidance and individual morphogenic modules.

The goal is to avoid two weak extremes:

- mapping every critic action directly to ad hoc engine tweaks
- adding more modules without improving the generator's controllability

Instead, critic actions should be translated into a compact set of reusable
generator controls. Modules then consume the subset they actually understand.

## Core Controls

Each control is normalized around `0.0`.

- `density`
  - Negative: open the field, reduce local accumulation
  - Positive: accumulate more marks and local occupation
- `openness`
  - Negative: condense and interlock forms
  - Positive: preserve negative space and structural breathing room
- `anchoring`
  - Negative: loosen structural fixation
  - Positive: stabilize, root, and counterweight the composition
- `branching`
  - Negative: fewer offshoots and secondary threads
  - Positive: more divergence, subdivision, and connective outgrowth
- `continuity`
  - Negative: more breakage, wobble, and fragmentation
  - Positive: smoother continuation and coherent extension
- `overlap`
  - Negative: flatter separation and less interpenetration
  - Positive: stronger layering, crossings, and spatial weave
- `directional_stress`
  - Negative: calmer directional field
  - Positive: stronger diagonals, counterflow, and directional strain
- `scale`
  - Negative: shorter, tighter, more local gestures
  - Positive: longer, larger, more field-spanning gestures
- `gesture_energy`
  - Negative: calmer mark behavior
  - Positive: more agitation, sweep, and expressive charge

## Why This Layer Exists

Critic actions such as `add_counterweight`, `increase_diagonal_stress`, or
`clarify_plane_depth_separation` should not directly encode stroke geometry.
They should resolve into these controls.

That gives us:

- better reuse across modules
- clearer harness behavior
- cleaner extension to future modules
- more meaningful regional directives

## Current Mapping Direction

The current engine resolves critic guidance into:

- `control_targets`
- `module_weight_overrides`
- `phase_biases`
- `regional_directives`

Resolution now happens at three levels:

- exact action mapping
- action-family defaults (`balance`, `focus`, `depth`, `motion`, `dynamics`, etc.)
- target-module emphasis (`01-balance`, `05-space`, `08-movement`, etc.)

The controls above should be the preferred mid-level vocabulary for future
guidance work.

## Active Module Support

The current implementation is strongest in the newer morphogenic packs, but the
`classic` pack now also has direct local control-vocabulary response instead of
only indirect scheduler/evaluator steering.

- `structure`
  - strongest controls: `anchoring`, `continuity`, `openness`, `scale`
- `gesture`
  - strongest controls: `gesture_energy`, `directional_stress`, `continuity`, `scale`

- `venation`
  - strongest controls: `anchoring`, `branching`, `continuity`, `scale`
- `differential`
  - strongest controls: `continuity`, `overlap`, `scale`, `branching`
- `rd_contour`
  - strongest controls: `continuity`, `openness`, `overlap`, `directional_stress`
- `physarum`
  - strongest controls: `density`, `gesture_energy`, `scale`, `overlap`
- `attractor`
  - strongest controls: `directional_stress`, `gesture_energy`, `scale`, `continuity`
- `disruptor`
  - strongest controls: `directional_stress`, `gesture_energy`, `openness`, `scale`

These are not exhaustive or final. They mark the current reliable steering
surface, with `hybrid-v1` still providing the deepest overall coverage.

## Recommended Critic Families To Prioritize

These Arnheim-side guidance families are the highest-value ones to deepen next.

- spatial balance
  - `add_counterweight`
  - `add_anchor`
  - `crop_reframe`
  - `redistribute_weight`
- depth and form
  - `clarify_plane_depth_separation`
  - `separate_depth_layers`
  - `strengthen_overlap`
  - `stabilize_overlap_order`
- dynamics
  - `increase_diagonal_stress`
  - `align_primary_motion_vectors`
  - `retune_tension`
  - `reconstruct_force_hierarchy`
- simplification
  - `simplify_contour`
  - `simplify_nonessential_detail`
  - `resolve_priority_conflicts`

## Near-Term Implementation Sequence

1. Resolve critic actions into `control_targets`.
2. Let `CanvasState` provide localized control profiles that combine:
   - global control targets
   - regional directive maps
3. Teach the active `hybrid-v1` agents to respond to those controls in real,
   module-specific ways.
4. Expand critic-action coverage by mapping more actions into this same
   vocabulary rather than adding one-off behaviors.
