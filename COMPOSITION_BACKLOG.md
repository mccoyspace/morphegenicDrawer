# Composition Backlog

Last updated: March 14, 2026

This file now tracks what is still compositionally or architecturally worth doing after the current painting-engine baseline. It is no longer just a wishlist for the first three style modules.

## Milestone

The repo is now feature-complete with respect to the planned first wave of
generation approaches. All major family slots from the current roadmap now have
an implemented baseline:

- territorial zoning
- scalar contouring
- Eden / DLA accretion
- phyllotaxis / motif-anchor generation
- flow advection
- transition-front / CA-BZ-inspired region dynamics

The backlog is therefore no longer organized around “what family is missing.”
It is organized around:

1. making the newer families more robust across fresh-seed critic panels
2. building stronger macro-composition tooling on top of those families
3. improving multi-objective critic-guided search and automation support

## Implemented Baseline

These items are no longer backlog work. They are part of the current working system and should be treated as the starting point for further exploration.

### Generator surfaces

- CLI generation through `run_painting.py`
- live monitor UI and HTTP API through `run_live_monitor.py`
- local generate -> critique -> branch harness through `scripts/run_critic_loop.py`
- resumable continuation from prior `session.json` artifacts
- frozen-strata branching for variational continuation
- machine-readable run outputs via `--json-summary`
- critic-ready `metrics_bundle.json` artifacts

### Current style-pack baseline

- `classic`
  - `structure`
  - `gesture`
  - `disruptor`
- `triad-v1`
  - `venation`
  - `rd_contour`
  - `attractor`
- `network-v1`
  - `differential`
  - `physarum`
  - `attractor`
- `hybrid-v1`
  - `venation`
  - `differential`
  - `rd_contour`
  - `physarum`
  - `attractor`
  - `disruptor`
- `territorial-v1`
  - `venation`
  - `differential`
  - `rd_contour`
  - `physarum`
  - `attractor`
  - `disruptor`
- `scalar-v1`
  - `structure`
  - `venation`
  - `differential`
  - `field_contour`
  - `physarum`
  - `gesture`
- `accretion-v1`
  - `structure`
  - `eden`
  - `field_contour`
  - `physarum`
  - `dla`
  - `disruptor`
- `phyllotaxis-v1`
  - `structure`
  - `phyllotaxis`
  - `venation`
  - `field_contour`
  - `gesture`
  - `disruptor`
- `advection-v1`
  - `structure`
  - `flow_advection`
  - `field_contour`
  - `physarum`
  - `gesture`
  - `disruptor`
- `transitions-v1`
  - `structure`
  - `transition_field`
  - `field_contour`
  - `flow_advection`
  - `physarum`
  - `disruptor`

### Current control and guidance baseline

- turn phases for non-`classic` packs:
  - `seed -> grow -> disrupt -> resolve`
- clustered multi-stroke commits per turn
- lightweight logical strata:
  - `scaffold`
  - `form`
  - `field`
  - `gesture`
  - `disruption`
- direct control-vocabulary response across both `classic` and newer morphogenic packs
- critic guidance mapped into:
  - parameter shifts
  - module weight overrides
  - phase biases
  - `control_targets`
  - regional directives
- territorial zoning is now a real shared substrate for `territorial-v1`,
  `scalar-v1`, `accretion-v1`, and `phyllotaxis-v1`
- scalar-field contouring beyond RD now exists through `field_contour`, with
  territory-aware seed selection, contour tracing, and critic guidance hooks
- Eden and DLA now exist as territory-aware accretion families, with critic
  guidance able to steer Eden toward anchored massing and DLA toward branching
  conduit / tension behavior
- phyllotaxis now exists as a territory-aware motif-anchor family, with critic
  guidance able to steer anchor placement, counterweight emphasis, and motif
  recurrence
- flow advection now exists as a territory-aware movement family, with critic
  guidance able to steer conduit / tension routing, directional coherence, and
  counterflow behavior through vector-field control rather than only stroke
  scoring
- transition-field fronts now exist as a territory-aware region-transition
  family, with critic guidance able to steer excitable front behavior across
  `form`, `field`, `conduit`, `tension`, and `reserve` zones

### Current critic-loop baseline

- external-critic-first architecture rather than embedding the critic as the primary orchestrator inside this repo
- canonical metrics coverage for:
  - `01-balance`
  - `02-shape`
  - `03-form`
  - `04-growth`
  - `05-space`
  - `08-movement`
  - `09-dynamics`
  - `10-expression`
- multi-seed panel testing for guidance changes
- acceptance-rule gating for branch evaluation
- best-iteration branch selection in the local harness

## High-Value Composition Directions Still Relevant

These are still strong next-generation composition directions for the engine itself.

### New module families

- no additional top-priority module family remains from the current roadmap
- next major work should shift toward deepening the newly added families and
  strengthening macro-composition / critic-search behavior across them

### Existing-family deepening

- space-colonization venation variants
  - open vs closed network behavior
  - flux-thickening and pruning passes
  - anchor-aware root placement
- differential growth variants
  - ribbon or width modulation
  - stronger buckling and closure control
  - region-aware growth pressure
- physarum variants
  - multi-source attraction and avoidance
  - network pruning or consolidation passes
  - transport hierarchy rather than only trail accumulation
- rd contour variants
  - alternate scalar fields beyond RD
  - stronger silhouette and contour simplification controls
- attractor / gesture variants
  - motif-scale anchors rather than only long expressive sweeps
  - stronger directional hierarchy and counterpoint control

### Macro-composition directions

- territorial zoning of the canvas so different module ecologies can inhabit or contest different regions
- stronger scaffold-first compositions with later stratum-specific revision passes
- motif insertion systems for anchors, counterweights, or recurring compositional landmarks
- branch workflows that freeze early strata and regenerate only selected later strata, stages, or regions
- richer region-aware composition plans rather than only local proposal biasing

## Residual Critic And Orchestration Work

These are still relevant, but the framing has changed from the older version of this file.

### Still worth doing

- deepen the mapping from critic actions into spatially meaningful generator controls
- extend branch selection beyond single aggregate improvement toward explicit multi-objective tradeoff handling
  - especially `02-shape` vs `03-form` vs `05-space`
- preserve more internal simulation state for continuation, not just stroke archives and history replay
- make guidance more stratum-targeted and stage-targeted rather than only globally biased
- add better artifact packaging for external automation
  - branch manifests
  - critic summaries
  - comparable preview sheets

### Critic metrics still pending or intentionally deferred

- `06-light`
- `07-color`

These should remain deferred until the generator has a more meaningful luminance/chroma model. They should not be faked just to claim full critic coverage.

### Direction change from the earlier plan

The following older ideas are no longer the preferred primary direction:

- embedding a monolithic global critic directly into the turn loop as the main architecture
- relying on the local evaluator alone as the long-term composition critic

Preferred direction now:

- keep local stroke evaluation inside the generator
- keep higher-level critique external or harness-driven by default
- let the harness decide when to evaluate, fork, reject, or continue
- keep UI workflows compatible with the same contracts used for automation

## Best next stages

If we were prioritizing from here, the strongest buckets would be:

1. Better macro-composition control
   - region plans
   - stratum-targeted revision
   - motif / anchor systems
2. Better critic-guided search
   - stronger multi-objective branch selection
   - richer continuation state
   - cleaner external harness packaging
3. Existing-family deepening
   - territorial, advection, accretion, scalar-contour, and transition-front
     robustness across fresh-seed panels

## Ranked Development Roadmap

This section is the recommended implementation order for the next phase of work.
It assumes the current engine, critic loop, and continuation baseline remain the
reference point.

### 1. Deepen `venation`, `differential`, and `physarum` first

Reason:

- these are already well integrated with the current control vocabulary
- they already play well with continuation, branching, and the critic loop
- they can improve quality faster than introducing a brand-new family with weak
  steering

Primary goals:

- improve `02-shape`, `03-form`, `04-growth`, and `05-space` without regressing
  `01-balance`
- make branch outcomes less brittle across seeds
- give the critic more family-specific corrective leverage

Current baseline after the first deepening pass:

- `venation` now has stronger anchor-aware root placement, pruning, and closure
  behavior
- `differential` now supports open/closed chains, growth pressure, and buckling
- `physarum` now supports source fields, conductivity, and consolidation
- resumed `hybrid-v1` branches now treat `venation` as `form` outside the
  initial `seed` phase so scaffold freezing does not fully disable it

Recommended sub-work:

- `venation`
  - flux-thickening and pruning variants
  - open-network vs closed-network modes
  - stronger anchor-aware root placement
- `differential`
  - closure and buckling controls
  - ribbon or width modulation
  - region-aware growth pressure
- `physarum`
  - multi-source attraction and avoidance
  - pruning / consolidation passes
  - transport hierarchy instead of only diffuse trail accumulation

Critic-loop requirements:

- expose family-specific parameter hooks that still resolve through
  `control_targets`
- make critic actions such as `add_anchor`, `simplify_contour`,
  `clarify_plane_depth_separation`, and `strengthen_overlap` produce visibly
  different behavior across these families
- evaluate changes with multi-seed acceptance panels rather than single-seed
  runs
- treat 4 seeds as the minimum panel size for accepting tuning changes into the
  baseline

### 2. Add Voronoi / Lloyd territorial zoning

Current baseline:

- initial territorial zoning is now implemented
- `territorial-v1` enables Voronoi / Lloyd territories by default
- zones currently influence seed selection, local control sampling, proposal
  scoring, and critic-generated `regional_directives`
- run outputs and metrics bundles now include territory summaries
- the live monitor can now overlay zone boundaries and labels directly on the
  preview canvas, with a territory sidebar and visibility toggle

Residual work:

- improve multi-seed acceptance rate beyond the current initial territorial
  baseline
- make zone permeability and boundary behavior more explicit in module logic
- add per-zone module ecologies and stronger contest/permeability rules
- expose more zone parameters and adjacency relationships directly in the live
  UI
- deepen critic strategies that operate on zone role, adjacency, and
  counterweight relationships

Reason:

- this is the biggest macro-composition gap in the current system
- it gives the critic something meaningful to steer above the local-stroke
  level
- it complements every existing module family rather than competing with them

Primary goals:

- assign regions or territories to different module ecologies
- control permeability between regions
- support composition-level balancing and counterweighting

Recommended sub-work:

- zone-map generator
- Lloyd relaxation / region regularization
- per-zone module weighting and control-target overrides
- critic-driven zone activation, suppression, densification, and opening

Critic-loop requirements:

- map `01-balance`, `03-form`, and `05-space` actions into zone-level changes
- support regional directives that target named or indexed zones
- make branch workflows able to freeze zone assignments while varying local
  growth inside them

### Revised Remaining Module Order After Territorial Baseline

Now that territorial zoning exists, the best next families are the ones that
can directly consume:

- zone roles such as `anchor`, `counterweight`, `form`, `reserve`, `conduit`,
  and `tension`
- zone masks and territory-local coverage
- boundary proximity and permeability
- critic-generated zone-targeted directives

Updated remaining order:

1. no unimplemented module family remains at the current roadmap scope
2. remaining work is now refinement, deepening, and macro-composition tooling

Reason for the change:

- territorial logic gives us a macro-compositional substrate
- the next strongest modules are the ones that can turn that substrate into
  visible shape, form, and spatial organization
- movement-heavy or state-transition-heavy systems still matter, but they now
  benefit from arriving after stronger zone-aware shape/form systems

### 3. Scalar-field contour baseline now exists

Implemented baseline:

- `field_contour` traces contours through composite scalar fields built from
  coverage, tension, influence, guidance, and territory-role structure
- `scalar-v1` uses territorial zoning by default and adds a clean contour-first
  pack that avoids the older dirty-agent worktree risk during research
- critic guidance now targets `field_contour` through stage weights,
  action-family mappings, target-module mappings, territory roles, and
  zone-aware proposal scoring

Current validation snapshot:

- fresh 4-seed single-iteration panel:
  - `output/scalar_panel_baseline/20260314-142227/panel_summary.md`
  - `1/4` accepted
- fresh 4-seed tuned + best-iteration panel:
  - `output/scalar_panel_best/20260314-142620/panel_summary.md`
  - `2/4` accepted

Residual contour-family work:

- richer scalar sources:
  - distance fields
  - zone-pressure fields
  - explicit boundary-distance fields
- threshold and band-count controls
- contour nesting and simplification controls
- better reserve-space protection without losing form gain
- more robust balance recovery on layout-stage seeds

Why this still matters:

- this family is now a real part of the engine rather than a backlog idea
- the remaining work is tuning and deepening, not first implementation

### 4. Eden / DLA accretion baseline now exists

Implemented baseline:

- `eden` and `dla` are now implemented
- `accretion-v1` enables territorial zoning by default and combines:
  - `structure`
  - `eden`
  - `field_contour`
  - `physarum`
  - `dla`
  - `disruptor`
- critic guidance can already steer the accretion family through:
  - `balance` and `depth-form` stage weighting
  - module overrides for `eden` vs `dla`
  - zone-aware seed selection and proposal scoring
  - territory-targeted regional directives

Current validation snapshot:

- fresh 4-seed critic panel:
  - `output/accretion_panel_baseline/20260314-154011/panel_summary.md`
  - `2/4` accepted

Why this family matters:

- the current engine was stronger at networks, contours, and gesture than at
  massing and boundary formation
- accretion families improve silhouette and form in ways the earlier ecology
  did not
- territorial zoning gives Eden a natural place to live:
  - accrete within `form` or `anchor` zones
  - preserve `reserve` zones
  - grow counterweights into weaker territories

Primary goals:

- build critic-steerable mass and edge formation
- improve `02-shape`, `03-form`, `04-growth`, and `05-space`

Residual accretion-family work:

- deepen Eden-style boundary accretion
  - richer nucleation control
  - anisotropic growth bias
  - edge smoothing
  - void preservation
- deepen DLA as the more unstable / expressive branch
  - sticking probability
  - walker confinement
  - pruning and thinning
- improve acceptance beyond the current `2/4` fresh-seed baseline
- expose territory overlays as a tuning aid during live accretion runs

Critic-loop requirements:

- critic actions should change nucleation, anisotropy, smoothing, and void
  retention rather than only module weight
- acceptance rules should explicitly guard against silhouette improvement that
  destroys space or balance

### 5. Phyllotaxis / motif-anchor baseline now exists

Implemented baseline:

- `phyllotaxis` is now implemented
- `phyllotaxis-v1` enables territorial zoning by default and combines:
  - `structure`
  - `phyllotaxis`
  - `venation`
  - `field_contour`
  - `gesture`
  - `disruptor`
- critic guidance can already steer the family through:
  - `balance`, `framing`, and `layout` stage weighting
  - module overrides for `phyllotaxis`
  - zone-aware seed selection and proposal scoring
  - territory-targeted regional directives

Current validation snapshot:

- fresh 4-seed critic panel:
  - `output/phyllotaxis_panel_baseline/20260314-172323/panel_summary.md`
  - `1/4` accepted

Why this family matters:

- territorial logic makes anchor placement much less arbitrary
- `anchor` and `counterweight` zones now provide natural destinations for motif
  systems and radial seeding
- these systems can strengthen balance without needing to dominate the whole
  ecology

Primary goals:

- improve `01-balance`, `02-shape`, and `05-space`
- support recurring anchors and compositional landmarks
- make territorial counterweights more explicit and memorable

Residual phyllotaxis-family work:

- phyllotactic seed generator
- anchor motif insertion
- recurrence / variation controls
- distortion and alignment against existing field structure
- territory-aware motif placement and counterweight assignment

Critic-loop requirements:

- critic actions should affect placement, scale, spacing, and recurrence of
  motifs rather than treat them like ordinary stroke families
- motifs should be targetable by territory role, especially `anchor` and
  `counterweight`

### 6. Flow-field / fluid-advection baseline now exists

Implemented baseline:

- `flow_advection` is now implemented
- `advection-v1` enables territorial zoning by default and combines:
  - `structure`
  - `flow_advection`
  - `field_contour`
  - `physarum`
  - `gesture`
  - `disruptor`
- critic guidance can already steer the family through:
  - `motion`, `dynamics`, `expression`, and `framing` action families
  - target-module mappings for `08-movement`, `09-dynamics`, and `10-expression`
  - zone-aware seed selection and proposal scoring
  - territory-targeted regional directives

Current validation snapshot:

- fresh 4-seed critic panel:
  - `output/advection_panel_fresh_baseline/20260314-180408/panel_summary.md`
  - `2/4` accepted

Why this family matters:

- this expands movement and dynamics without duplicating the current gesture
  layer directly
- it creates a stronger field-based substrate for later state-transition and
  region-transition work
- territorial logic makes conduit/tension-channel flow, counterflow, and vector
  masks much more meaningful than they would have been earlier

Primary goals:

- improve `08-movement`, `09-dynamics`, and `10-expression`
- create stronger large-scale directional coherence and counterflow

Residual advection-family work:

- persistent vector-field substrate
- advection-based stroke families
- turbulence / curl / divergence controls
- regional vector overrides and field masks
- stronger form recovery during layout/depth-form guided branches
- less expression collapse during aggressive motion correction

Critic-loop requirements:

- map movement and dynamics actions into vector-field parameters, not only
  stroke scoring
- support regional counterflow and dominant-direction correction

### 7. Transition-field / CA / BZ-inspired region-transition baseline now exists

Implemented baseline:

- `transition_field` is now implemented
- `transitions-v1` enables territorial zoning by default and combines:
  - `structure`
  - `transition_field`
  - `field_contour`
  - `flow_advection`
  - `physarum`
  - `disruptor`
- critic guidance can already steer the family through:
  - `depth`, `motion`, `dynamics`, `contour`, `expression`, and `composition`
    action families
  - target-module mappings for `04-growth`, `05-space`, `08-movement`,
    `09-dynamics`, and `10-expression`
  - zone-aware seed selection and proposal scoring
  - territory-targeted regional directives

Current validation snapshot:

- fresh 4-seed critic panel:
  - `output/transitions_panel_tuned/20260314-182735/panel_summary.md`
  - `1/4` accepted

Why this family matters:

- it gives the engine its first explicit region-transition / excitable-front
  ecology instead of only contour, transport, and accretion ecologies
- it lets critic guidance push event-like fronts across territory roles instead
  of treating CA/BZ ideas as purely free-running simulation
- it pairs naturally with the existing `field_contour` and `flow_advection`
  families, which means transition fronts can now participate in both shape/form
  repair and movement/dynamics work

Primary goals:

- improve `04-growth`, `05-space`, `08-movement`, `09-dynamics`, and
  `10-expression`
- create territory-local transition behavior rather than only local strokes

Residual transition-family work:

- masked excitation / inhibition fields
- region-state transitions
- damping and persistence controls
- event-driven state flips between territories or strata
- stronger `03-form` recovery under layout / depth-form guided branches
- more robust `05-space` preservation when transition fronts intensify
- higher acceptance under fresh-seed best-iteration panels

Critic-loop requirements:

- use these systems as region-transition or event layers, not as free-running
  global simulations
- require strong acceptance gates so expressive gains do not overwhelm shape,
  form, or space

## Roadmap Guidance

Across all phases, new work should follow the same discipline:

- every new family should define which critic modules it is expected to improve
- every new family should expose branch-safe controls rather than only opaque
  internal randomness
- every new family should work with continuation, frozen strata, and multi-seed
  evaluation
- no new family should bypass the existing guidance layer just because it is
  visually novel
