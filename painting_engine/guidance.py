from __future__ import annotations

from typing import Any

from .config import EngineConfig
from .state import CanvasState

STRATUM_BY_AGENT: dict[str, str] = {
    "structure": "scaffold",
    "phyllotaxis": "scaffold",
    "venation": "scaffold",
    "differential": "form",
    "eden": "form",
    "rd_contour": "form",
    "field_contour": "form",
    "flow_advection": "field",
    "transition_field": "field",
    "gesture": "gesture",
    "physarum": "field",
    "dla": "field",
    "attractor": "disruption",
    "disruptor": "disruption",
}

PHASE_STRATUM_OVERRIDES: dict[tuple[str, str], str] = {
    ("venation", "grow"): "form",
    ("venation", "resolve"): "form",
    ("venation", "disrupt"): "form",
    ("phyllotaxis", "grow"): "form",
    ("phyllotaxis", "resolve"): "form",
    ("flow_advection", "resolve"): "gesture",
}

CONTROL_TARGET_DEFAULTS: dict[str, float] = {
    "density": 0.0,
    "openness": 0.0,
    "anchoring": 0.0,
    "branching": 0.0,
    "continuity": 0.0,
    "overlap": 0.0,
    "directional_stress": 0.0,
    "scale": 0.0,
    "gesture_energy": 0.0,
}

STAGE_AGENT_WEIGHTS: dict[str, dict[str, float]] = {
    "layout": {
        "structure": 1.35,
        "phyllotaxis": 1.38,
        "venation": 1.25,
        "differential": 1.2,
        "eden": 1.30,
        "rd_contour": 1.04,
        "field_contour": 1.28,
        "flow_advection": 0.90,
        "transition_field": 0.84,
        "dla": 0.92,
        "attractor": 0.82,
        "disruptor": 0.78,
    },
    "depth-form": {
        "phyllotaxis": 1.18,
        "venation": 1.22,
        "differential": 1.28,
        "eden": 1.24,
        "rd_contour": 1.12,
        "field_contour": 1.32,
        "flow_advection": 1.08,
        "transition_field": 1.12,
        "physarum": 1.02,
        "dla": 1.08,
        "attractor": 0.74,
        "disruptor": 0.68,
    },
    "value": {
        "phyllotaxis": 1.06,
        "eden": 1.08,
        "rd_contour": 1.08,
        "field_contour": 1.14,
        "flow_advection": 0.98,
        "transition_field": 1.00,
        "differential": 1.05,
        "physarum": 0.95,
        "dla": 0.96,
    },
    "chromatic": {
        "physarum": 1.1,
        "attractor": 1.05,
        "rd_contour": 0.95,
    },
    "energy": {
        "phyllotaxis": 0.82,
        "dla": 1.16,
        "flow_advection": 1.30,
        "transition_field": 1.24,
        "attractor": 1.35,
        "disruptor": 1.35,
        "physarum": 1.1,
        "venation": 0.88,
        "differential": 0.9,
        "eden": 0.86,
    },
    "meaning": {
        "phyllotaxis": 1.10,
        "gesture": 1.15,
        "flow_advection": 1.12,
        "transition_field": 1.14,
        "physarum": 1.1,
        "attractor": 1.1,
        "rd_contour": 0.95,
    },
}

STAGE_PHASE_BIASES: dict[str, dict[str, float]] = {
    "layout": {"seed": 1.24, "grow": 1.1, "disrupt": 0.78, "resolve": 0.98},
    "depth-form": {"seed": 1.05, "grow": 1.16, "disrupt": 0.78, "resolve": 1.16},
    "value": {"grow": 1.08, "resolve": 1.05},
    "chromatic": {"grow": 1.02, "disrupt": 1.05, "resolve": 0.96},
    "energy": {"seed": 0.92, "grow": 1.12, "disrupt": 1.26, "resolve": 0.88},
    "meaning": {"grow": 1.04, "disrupt": 0.94, "resolve": 1.18},
}

STAGE_CONTROL_TARGETS: dict[str, dict[str, float]] = {
    "layout": {
        "anchoring": 0.46,
        "continuity": 0.28,
        "openness": 0.08,
        "overlap": -0.04,
        "scale": 0.1,
        "gesture_energy": -0.12,
    },
    "depth-form": {
        "overlap": -0.02,
        "continuity": 0.30,
        "openness": 0.18,
        "anchoring": 0.14,
        "scale": 0.08,
        "gesture_energy": -0.06,
        "directional_stress": -0.04,
    },
    "value": {
        "density": 0.10,
        "continuity": 0.14,
        "openness": 0.06,
    },
    "chromatic": {
        "gesture_energy": 0.10,
        "overlap": 0.08,
    },
    "energy": {
        "directional_stress": 0.54,
        "gesture_energy": 0.48,
        "scale": 0.18,
        "continuity": -0.08,
    },
    "meaning": {
        "anchoring": 0.18,
        "continuity": 0.24,
        "gesture_energy": 0.18,
        "openness": 0.06,
    },
}

ACTION_ALIAS_MAP: dict[str, str] = {
    "prune_nonessential_detail": "simplify_nonessential_detail",
    "reduce_competing_foci": "crop_reframe",
    "suppress_conflicting_edges": "simplify_contour",
    "remove_low_value_variation": "normalize_non_diagnostic_variation",
    "align_secondary_vectors": "align_primary_motion_vectors",
    "strengthen_a_dominant_vector": "align_primary_motion_vectors",
    "strengthen_a_dominant_directional_cue": "align_primary_motion_vectors",
    "preserve_dynamic_energy_under_cleanup": "preserve_energy_under_cleanup",
    "preserve_motion_energy_under_cleanup": "preserve_energy_under_cleanup",
    "move_element": "redistribute_weight",
    "scale_element": "crop_reframe",
    "adjust_contrast": "simplify_nonessential_detail",
    "make_intent_statement_explicit": "strengthen_symbolic_signal",
    "align_structural_choices_with_affect": "strengthen_symbolic_signal",
}

ACTION_FAMILY_EFFECTS: dict[str, dict[str, Any]] = {
    "balance": {
        "module_weight_overrides": {"structure": 1.08, "phyllotaxis": 1.22, "venation": 1.12, "differential": 1.08, "eden": 1.10, "field_contour": 1.05},
        "phase_biases": {"seed": 1.06, "resolve": 1.05},
        "control_targets": {"anchoring": 0.20, "openness": 0.12},
    },
    "focus": {
        "module_weight_overrides": {"structure": 1.04, "phyllotaxis": 1.08, "rd_contour": 0.92, "field_contour": 1.06, "physarum": 0.94},
        "phase_biases": {"resolve": 1.08, "disrupt": 0.90},
        "control_targets": {"density": -0.14, "openness": 0.16, "continuity": 0.10},
    },
    "depth": {
        "module_weight_overrides": {"phyllotaxis": 1.08, "differential": 1.14, "venation": 1.12, "eden": 1.14, "rd_contour": 1.06, "field_contour": 1.14, "flow_advection": 1.04, "transition_field": 1.08, "physarum": 1.02, "dla": 1.06, "attractor": 0.92, "disruptor": 0.84},
        "phase_biases": {"grow": 1.10, "resolve": 1.08, "disrupt": 0.88},
        "control_targets": {"overlap": 0.04, "openness": 0.18, "anchoring": 0.10, "continuity": 0.12},
    },
    "motion": {
        "module_weight_overrides": {"flow_advection": 1.20, "transition_field": 1.12, "attractor": 1.10, "disruptor": 1.08, "physarum": 1.05},
        "phase_biases": {"grow": 1.06, "disrupt": 1.08},
        "control_targets": {"directional_stress": 0.18, "continuity": 0.10, "gesture_energy": 0.10},
    },
    "dynamics": {
        "module_weight_overrides": {"flow_advection": 1.24, "transition_field": 1.28, "dla": 1.14, "attractor": 1.12, "disruptor": 1.12, "physarum": 1.04},
        "phase_biases": {"grow": 1.08, "disrupt": 1.12},
        "control_targets": {"directional_stress": 0.24, "gesture_energy": 0.18, "scale": 0.08},
    },
    "contour": {
        "module_weight_overrides": {"rd_contour": 0.92, "field_contour": 1.12, "flow_advection": 1.08, "transition_field": 1.06, "physarum": 0.95},
        "phase_biases": {"resolve": 1.06},
        "control_targets": {"density": -0.12, "continuity": 0.12, "openness": 0.08},
    },
    "contrast": {
        "module_weight_overrides": {"rd_contour": 0.96, "field_contour": 1.08, "flow_advection": 1.08, "physarum": 0.96},
        "phase_biases": {"resolve": 1.04},
        "control_targets": {"density": -0.10, "openness": 0.10, "continuity": 0.08},
    },
    "preservation": {
        "module_weight_overrides": {"attractor": 1.05, "disruptor": 1.05, "physarum": 1.03},
        "phase_biases": {"resolve": 1.05},
        "control_targets": {"gesture_energy": 0.14, "continuity": 0.12, "anchoring": 0.06},
    },
    "expression": {
        "module_weight_overrides": {"phyllotaxis": 1.04, "flow_advection": 1.12, "transition_field": 1.12, "attractor": 1.06, "physarum": 1.04, "gesture": 1.08},
        "phase_biases": {"grow": 1.04, "resolve": 1.05},
        "control_targets": {"gesture_energy": 0.14, "anchoring": 0.08, "scale": 0.08},
    },
    "framing": {
        "module_weight_overrides": {"structure": 1.04, "phyllotaxis": 1.16, "flow_advection": 1.04, "rd_contour": 0.94, "field_contour": 1.06, "attractor": 0.92},
        "phase_biases": {"seed": 1.06, "resolve": 1.05},
        "control_targets": {"openness": 0.18, "scale": -0.08, "density": -0.10},
    },
    "composition": {
        "module_weight_overrides": {"structure": 1.04, "phyllotaxis": 1.14, "flow_advection": 1.10, "transition_field": 1.08, "venation": 1.04, "differential": 1.04, "eden": 1.08, "field_contour": 1.04, "dla": 1.02},
        "control_targets": {"anchoring": 0.10, "continuity": 0.08},
    },
}

TARGET_MODULE_EFFECTS: dict[str, dict[str, Any]] = {
    "01-balance": {
        "module_weight_overrides": {"structure": 1.08, "phyllotaxis": 1.24, "flow_advection": 1.04, "venation": 1.10, "eden": 1.12, "field_contour": 1.04},
        "control_targets": {"anchoring": 0.18, "openness": 0.10},
    },
    "02-shape": {
        "module_weight_overrides": {"phyllotaxis": 1.18, "venation": 1.18, "differential": 1.12, "eden": 1.24, "rd_contour": 1.16, "field_contour": 1.22, "flow_advection": 1.06, "physarum": 0.92, "dla": 1.02, "attractor": 0.88, "disruptor": 0.78},
        "phase_biases": {"grow": 1.08, "resolve": 1.12, "disrupt": 0.78},
        "control_targets": {"continuity": 0.28, "density": -0.12, "openness": 0.22, "anchoring": 0.18, "overlap": -0.18, "scale": 0.10, "gesture_energy": -0.12, "directional_stress": -0.08},
    },
    "03-form": {
        "module_weight_overrides": {"phyllotaxis": 1.12, "differential": 1.18, "venation": 1.12, "eden": 1.22, "rd_contour": 1.04, "field_contour": 1.24, "flow_advection": 1.12, "transition_field": 1.10, "physarum": 1.00, "dla": 1.10, "attractor": 0.86, "disruptor": 0.74},
        "phase_biases": {"grow": 1.10, "resolve": 1.14, "disrupt": 0.76},
        "control_targets": {"anchoring": 0.16, "continuity": 0.20, "openness": 0.16, "overlap": -0.12, "scale": 0.08, "gesture_energy": -0.08, "directional_stress": -0.06},
    },
    "04-growth": {
        "module_weight_overrides": {"venation": 1.10, "differential": 1.08, "transition_field": 1.18, "eden": 1.14, "physarum": 1.04, "dla": 1.18},
        "control_targets": {"branching": 0.18, "density": 0.08, "scale": 0.08},
    },
    "05-space": {
        "module_weight_overrides": {"phyllotaxis": 1.10, "rd_contour": 1.04, "field_contour": 1.20, "flow_advection": 1.10, "transition_field": 1.06, "eden": 1.04, "physarum": 0.96, "dla": 1.06},
        "control_targets": {"openness": 0.18, "density": -0.10, "scale": 0.08},
    },
    "08-movement": {
        "module_weight_overrides": {"flow_advection": 1.28, "transition_field": 1.14, "dla": 1.12, "attractor": 1.10, "disruptor": 1.08, "physarum": 1.04},
        "control_targets": {"directional_stress": 0.18, "gesture_energy": 0.12, "continuity": 0.08},
    },
    "09-dynamics": {
        "module_weight_overrides": {"flow_advection": 1.30, "transition_field": 1.28, "dla": 1.16, "attractor": 1.12, "disruptor": 1.10},
        "control_targets": {"directional_stress": 0.22, "gesture_energy": 0.16, "overlap": 0.08},
    },
    "10-expression": {
        "module_weight_overrides": {"phyllotaxis": 1.08, "flow_advection": 1.16, "transition_field": 1.12, "gesture": 1.08, "dla": 1.08, "attractor": 1.06, "physarum": 1.04},
        "control_targets": {"gesture_energy": 0.16, "anchoring": 0.08, "scale": 0.08},
    },
}

ACTION_EFFECTS: dict[str, dict[str, Any]] = {
    "add_counterweight": {
        "parameter_shifts": {"order_chaos_bias_shift": -0.08},
        "module_weight_overrides": {"structure": 1.2, "phyllotaxis": 1.28, "venation": 1.25, "differential": 1.15, "eden": 1.18},
        "phase_biases": {"seed": 1.1, "resolve": 1.08, "disrupt": 0.92},
        "control_targets": {"anchoring": 0.46, "openness": 0.18, "scale": 0.08},
    },
    "redistribute_weight": {
        "parameter_shifts": {"order_chaos_bias_shift": -0.05},
        "module_weight_overrides": {"structure": 1.15, "venation": 1.12, "rd_contour": 1.08, "field_contour": 1.10},
        "phase_biases": {"seed": 1.08, "resolve": 1.06},
        "control_targets": {"anchoring": 0.28, "density": -0.10, "openness": 0.18},
    },
    "crop_reframe": {
        "parameter_shifts": {"commits_per_turn_shift": -1},
        "module_weight_overrides": {"structure": 1.05, "phyllotaxis": 1.12, "flow_advection": 1.06, "rd_contour": 0.9, "attractor": 0.88},
        "phase_biases": {"seed": 1.12, "grow": 1.04, "disrupt": 0.88},
        "control_targets": {"openness": 0.28, "scale": -0.16, "density": -0.12},
    },
    "simplify_contour": {
        "parameter_shifts": {"commits_per_turn_shift": -1},
        "module_weight_overrides": {"rd_contour": 0.75, "field_contour": 1.10, "physarum": 0.9},
        "phase_biases": {"resolve": 1.2, "disrupt": 0.82},
        "control_targets": {"continuity": 0.18, "density": -0.18, "overlap": -0.10},
    },
    "normalize_group_internals": {
        "parameter_shifts": {"commits_per_turn_shift": -1},
        "module_weight_overrides": {"venation": 1.14, "differential": 1.10, "rd_contour": 1.06, "field_contour": 1.12, "physarum": 0.86, "attractor": 0.92, "disruptor": 0.80},
        "phase_biases": {"grow": 1.04, "resolve": 1.12, "disrupt": 0.86},
        "control_targets": {"continuity": 0.30, "density": -0.08, "openness": 0.18, "anchoring": 0.12, "overlap": -0.18, "gesture_energy": -0.14, "directional_stress": -0.08},
    },
    "normalize_non_diagnostic_variation": {
        "parameter_shifts": {"commits_per_turn_shift": -1},
        "module_weight_overrides": {"rd_contour": 0.8, "attractor": 0.92},
        "control_targets": {"continuity": 0.16, "gesture_energy": -0.14, "directional_stress": -0.10},
    },
    "increase_key_differentiators": {
        "module_weight_overrides": {"venation": 1.22, "differential": 1.16, "rd_contour": 1.10, "field_contour": 1.14, "physarum": 0.92, "attractor": 0.96, "disruptor": 0.90},
        "phase_biases": {"grow": 1.08, "resolve": 1.06},
        "control_targets": {"scale": 0.20, "branching": 0.06, "continuity": 0.14, "anchoring": 0.16, "openness": 0.12, "overlap": -0.08, "directional_stress": 0.04},
    },
    "increase_diagonal_stress": {
        "parameter_shifts": {"order_chaos_bias_shift": 0.08},
        "module_weight_overrides": {"flow_advection": 1.32, "transition_field": 1.26, "dla": 1.18, "attractor": 1.3, "disruptor": 1.25, "physarum": 1.08},
        "phase_biases": {"grow": 1.1, "disrupt": 1.28, "resolve": 0.9},
        "control_targets": {"directional_stress": 0.58, "gesture_energy": 0.36, "scale": 0.18},
    },
    "reconstruct_force_hierarchy": {
        "parameter_shifts": {"order_chaos_bias_shift": 0.04},
        "module_weight_overrides": {"attractor": 1.2, "disruptor": 1.18, "differential": 1.05},
        "phase_biases": {"grow": 1.08, "disrupt": 1.18, "resolve": 0.92},
        "control_targets": {"directional_stress": 0.34, "anchoring": 0.18, "continuity": 0.14},
    },
    "align_primary_motion_vectors": {
        "module_weight_overrides": {"flow_advection": 1.30, "transition_field": 1.18, "attractor": 1.18, "disruptor": 1.15, "physarum": 1.1},
        "phase_biases": {"grow": 1.08, "disrupt": 1.16},
        "control_targets": {"directional_stress": 0.42, "continuity": 0.18, "gesture_energy": 0.16},
    },
    "add_bridge_accent": {
        "parameter_shifts": {"commits_per_turn_shift": 1},
        "module_weight_overrides": {"physarum": 1.18, "gesture": 1.15, "rd_contour": 1.05},
        "phase_biases": {"grow": 1.12, "resolve": 1.05},
        "control_targets": {"overlap": 0.26, "continuity": 0.14, "density": 0.08},
    },
    "retune_tension": {
        "module_weight_overrides": {"flow_advection": 1.14, "transition_field": 1.20, "attractor": 1.08, "disruptor": 1.08, "rd_contour": 0.95},
        "control_targets": {"gesture_energy": 0.22, "directional_stress": 0.18, "continuity": -0.04},
    },
    "retune_abstraction_level": {
        "parameter_shifts": {"commits_per_turn_shift": -1},
        "module_weight_overrides": {"rd_contour": 0.82, "field_contour": 1.08, "attractor": 0.94, "physarum": 0.95},
        "control_targets": {"density": -0.08, "openness": 0.12, "scale": -0.06},
    },
    "strengthen_overlap": {
        "module_weight_overrides": {"rd_contour": 1.15, "physarum": 1.1, "differential": 1.05},
        "control_targets": {"overlap": 0.46, "density": 0.10, "openness": -0.10},
    },
    "stabilize_overlap_order": {
        "module_weight_overrides": {"differential": 1.15, "venation": 1.08, "rd_contour": 1.06},
        "control_targets": {"overlap": 0.22, "continuity": 0.18, "anchoring": 0.14},
    },
    "clarify_plane_depth_separation": {
        "module_weight_overrides": {"differential": 1.20, "venation": 1.14, "eden": 1.16, "rd_contour": 1.00, "field_contour": 1.16, "flow_advection": 1.10, "transition_field": 1.08, "physarum": 0.96, "dla": 1.04, "attractor": 0.82, "disruptor": 0.72},
        "phase_biases": {"grow": 1.12, "resolve": 1.18, "disrupt": 0.72},
        "control_targets": {"openness": 0.30, "continuity": 0.24, "anchoring": 0.22, "overlap": -0.16, "scale": 0.06, "gesture_energy": -0.08, "directional_stress": -0.06},
    },
    "reduce_conflicting_overlaps": {
        "parameter_shifts": {"commits_per_turn_shift": -1},
        "module_weight_overrides": {"differential": 1.18, "venation": 1.12, "rd_contour": 0.94, "field_contour": 1.12, "flow_advection": 1.08, "physarum": 0.88, "attractor": 0.84, "disruptor": 0.70},
        "phase_biases": {"grow": 1.08, "resolve": 1.18, "disrupt": 0.72},
        "control_targets": {"openness": 0.24, "continuity": 0.22, "anchoring": 0.10, "density": -0.06, "overlap": -0.26, "gesture_energy": -0.06},
    },
    "separate_depth_layers": {
        "module_weight_overrides": {"differential": 1.18, "venation": 1.12, "physarum": 0.96, "rd_contour": 0.98, "attractor": 0.88, "disruptor": 0.78},
        "phase_biases": {"grow": 1.10, "resolve": 1.12, "disrupt": 0.76},
        "control_targets": {"openness": 0.28, "continuity": 0.18, "anchoring": 0.12, "overlap": -0.08, "scale": 0.06},
    },
    "stabilize_projection_relations": {
        "module_weight_overrides": {"differential": 1.16, "structure": 1.08, "flow_advection": 1.06, "venation": 1.06, "attractor": 0.92, "disruptor": 0.88},
        "phase_biases": {"resolve": 1.10, "disrupt": 0.88},
        "control_targets": {"anchoring": 0.18, "continuity": 0.18, "directional_stress": -0.08, "gesture_energy": -0.04},
    },
    "add_anchor": {
        "module_weight_overrides": {"structure": 1.22, "phyllotaxis": 1.34, "venation": 1.25, "differential": 1.12, "eden": 1.16},
        "phase_biases": {"seed": 1.18, "resolve": 1.08},
        "control_targets": {"anchoring": 0.56, "scale": 0.08, "continuity": 0.12},
    },
    "preserve_energy_under_cleanup": {
        "module_weight_overrides": {"flow_advection": 1.14, "transition_field": 1.10, "attractor": 1.12, "disruptor": 1.1, "physarum": 1.05},
        "control_targets": {"gesture_energy": 0.24, "directional_stress": 0.18, "continuity": 0.08},
    },
    "simplify_nonessential_detail": {
        "parameter_shifts": {"commits_per_turn_shift": -1},
        "module_weight_overrides": {"rd_contour": 0.8, "field_contour": 1.08, "physarum": 0.9},
        "control_targets": {"density": -0.16, "openness": 0.16, "continuity": 0.12},
    },
    "realign_primary_axes": {
        "module_weight_overrides": {"structure": 1.12, "venation": 1.1, "differential": 1.08},
        "phase_biases": {"seed": 1.14, "grow": 1.06, "disrupt": 0.9},
        "control_targets": {"continuity": 0.18, "anchoring": 0.18, "directional_stress": 0.10},
    },
    "strengthen_symbolic_signal": {
        "module_weight_overrides": {"gesture": 1.18, "transition_field": 1.14, "attractor": 1.08, "physarum": 1.05},
        "control_targets": {"gesture_energy": 0.22, "anchoring": 0.12, "scale": 0.10},
    },
    "resolve_priority_conflicts": {
        "parameter_shifts": {"commits_per_turn_shift": -1},
        "module_weight_overrides": {"structure": 1.08, "gesture": 1.08, "flow_advection": 1.10, "rd_contour": 0.92, "field_contour": 1.08},
        "phase_biases": {"resolve": 1.18, "disrupt": 0.84},
        "control_targets": {"anchoring": 0.20, "density": -0.10, "continuity": 0.18},
    },
}


def default_stratum_for_agent(agent_name: str, phase: str | None = None) -> str:
    if phase is not None:
        override = PHASE_STRATUM_OVERRIDES.get((agent_name, str(phase).strip()))
        if override:
            return override
    return STRATUM_BY_AGENT.get(agent_name, "field")


def _safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _infer_action_family(action_id: str) -> str:
    token = str(action_id or "").strip()
    explicit = {
        "add_anchor": "balance",
        "add_counterweight": "balance",
        "adjust_contrast": "contrast",
        "align_primary_motion_vectors": "motion",
        "align_secondary_vectors": "motion",
        "align_structural_choices_with_affect": "expression",
        "clarify_plane_depth_separation": "depth",
        "crop_reframe": "framing",
        "increase_diagonal_stress": "dynamics",
        "make_intent_statement_explicit": "expression",
        "move_element": "balance",
        "preserve_dynamic_energy_under_cleanup": "preservation",
        "preserve_energy_under_cleanup": "preservation",
        "preserve_motion_energy_under_cleanup": "preservation",
        "prune_nonessential_detail": "contour",
        "redistribute_weight": "balance",
        "reduce_competing_foci": "focus",
        "remove_low_value_variation": "contrast",
        "retune_abstraction_level": "expression",
        "retune_tension": "dynamics",
        "scale_element": "balance",
        "simplify_contour": "contour",
        "stabilize_projection_relations": "depth",
        "strengthen_overlap": "depth",
        "strengthen_a_dominant_directional_cue": "motion",
        "strengthen_a_dominant_vector": "motion",
        "suppress_conflicting_edges": "focus",
        "temperature_shift": "color",
    }
    if token in explicit:
        return explicit[token]
    if token.startswith("crop_"):
        return "framing"
    if token.startswith("reduce_") or token.startswith("suppress_"):
        return "focus"
    if token.startswith("increase_") or "tension" in token:
        return "dynamics"
    if token.startswith("simplify_") or "contour" in token:
        return "contour"
    if token.startswith("align_") and "affect" in token:
        return "expression"
    if token.startswith("align_"):
        return "motion"
    if token.startswith("strengthen_") or token.startswith("clarify_"):
        return "depth"
    if token.startswith("adjust_") or token.startswith("remove_"):
        return "contrast"
    if token.startswith("temperature_"):
        return "color"
    if token.startswith("preserve_"):
        return "preservation"
    return "composition"


def _infer_action_direction(action_id: str) -> str:
    token = str(action_id or "").strip()
    if token.startswith("reduce_") or token.startswith("remove_") or token.startswith("suppress_"):
        return "reduce"
    if token.startswith("increase_") or token.startswith("add_") or token.startswith("strengthen_"):
        return "increase"
    if token.startswith("preserve_"):
        return "preserve"
    if token.startswith("align_"):
        return "align"
    if token.startswith("clarify_") or token.startswith("simplify_"):
        return "clarify"
    return "adjust"


def _scale_weight(value: float, strength: float) -> float:
    return 1.0 + (float(value) - 1.0) * float(strength)


def _apply_effect_bundle(
    *,
    module_weights: dict[str, float],
    parameter_shifts: dict[str, Any],
    phase_biases: dict[str, float],
    control_targets: dict[str, float],
    effect: dict[str, Any],
    strength: float,
) -> None:
    scaled_strength = max(0.0, min(1.25, float(strength)))
    for key, value in _safe_dict(effect.get("module_weight_overrides")).items():
        module_weights[str(key)] = float(module_weights.get(str(key), 1.0)) * _scale_weight(float(value), scaled_strength)

    params = _safe_dict(effect.get("parameter_shifts"))
    parameter_shifts["order_chaos_bias_shift"] += float(params.get("order_chaos_bias_shift", 0.0)) * scaled_strength
    parameter_shifts["proposals_per_agent_shift"] += int(round(int(params.get("proposals_per_agent_shift", 0)) * scaled_strength))
    parameter_shifts["commits_per_turn_shift"] += int(round(int(params.get("commits_per_turn_shift", 0)) * scaled_strength))

    for phase_name, weight in _safe_dict(effect.get("phase_biases")).items():
        phase_biases[str(phase_name)] = float(phase_biases.get(str(phase_name), 1.0)) * _scale_weight(float(weight), scaled_strength)

    for key, value in _safe_dict(effect.get("control_targets")).items():
        if key not in control_targets:
            continue
        control_targets[key] = float(control_targets.get(key, 0.0)) + float(value) * scaled_strength


def resolve_guidance_payload(
    payload: dict[str, Any] | None,
    *,
    style_pack: str,
) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None

    guidance = dict(payload.get("guidance", payload))
    if not isinstance(guidance, dict):
        return None

    resolved: dict[str, Any] = {
        "guidance_id": str(guidance.get("guidance_id", "")).strip() or "guidance-local",
        "mode": str(guidance.get("mode", "advisory")).strip() or "advisory",
        "intent": str(guidance.get("intent", "")).strip() or None,
        "stage_id": str(guidance.get("stage_id", "")).strip() or None,
        "expires_after_turns": guidance.get("expires_after_turns"),
        "notes": str(guidance.get("notes", "")).strip() or None,
        "source": _safe_dict(guidance.get("source")),
        "regional_directives": [item for item in _safe_list(guidance.get("regional_directives")) if isinstance(item, dict)],
        "guidance_actions": [item for item in _safe_list(guidance.get("guidance_actions")) if isinstance(item, dict)],
        "module_weight_overrides": {},
        "parameter_shifts": {
            "order_chaos_bias_shift": 0.0,
            "proposals_per_agent_shift": 0,
            "commits_per_turn_shift": 0,
        },
        "phase_biases": {},
        "control_targets": dict(CONTROL_TARGET_DEFAULTS),
        "stratum_hints": {},
    }
    normalized_actions: list[dict[str, Any]] = []
    for item in [row for row in _safe_list(guidance.get("guidance_actions")) if isinstance(row, dict)]:
        raw_action_id = str(item.get("action_id", item.get("action", ""))).strip()
        if not raw_action_id:
            continue
        canonical_action_id = ACTION_ALIAS_MAP.get(raw_action_id, raw_action_id)
        normalized = dict(item)
        normalized["action_id"] = canonical_action_id
        if canonical_action_id != raw_action_id:
            normalized["raw_action_id"] = raw_action_id
        normalized["action_family"] = str(
            normalized.get("action_family") or _infer_action_family(raw_action_id)
        ).strip() or _infer_action_family(canonical_action_id)
        normalized["direction"] = str(
            normalized.get("direction") or _infer_action_direction(raw_action_id)
        ).strip() or _infer_action_direction(canonical_action_id)
        normalized_actions.append(normalized)
    resolved["guidance_actions"] = normalized_actions

    module_weights: dict[str, float] = {}
    explicit_weights = _safe_dict(guidance.get("module_weight_overrides"))
    for name, weight in explicit_weights.items():
        try:
            module_weights[str(name)] = float(weight)
        except (TypeError, ValueError):
            continue

    param_shifts = _safe_dict(guidance.get("parameter_shifts"))
    if "order_chaos_bias_shift" in param_shifts:
        resolved["parameter_shifts"]["order_chaos_bias_shift"] += float(param_shifts["order_chaos_bias_shift"])
    if "proposals_per_agent_shift" in param_shifts:
        resolved["parameter_shifts"]["proposals_per_agent_shift"] += int(param_shifts["proposals_per_agent_shift"])
    if "commits_per_turn_shift" in param_shifts:
        resolved["parameter_shifts"]["commits_per_turn_shift"] += int(param_shifts["commits_per_turn_shift"])

    stage_id = resolved["stage_id"]
    if stage_id in STAGE_AGENT_WEIGHTS:
        for agent_name, weight in STAGE_AGENT_WEIGHTS[stage_id].items():
            module_weights[agent_name] = float(module_weights.get(agent_name, 1.0)) * float(weight)
    phase_biases: dict[str, float] = {
        key: float(value) for key, value in STAGE_PHASE_BIASES.get(stage_id, {}).items()
    }
    control_targets: dict[str, float] = dict(CONTROL_TARGET_DEFAULTS)
    explicit_controls = _safe_dict(guidance.get("control_targets"))
    for key, value in explicit_controls.items():
        if key not in control_targets:
            continue
        control_targets[key] += float(value)
    for key, value in STAGE_CONTROL_TARGETS.get(stage_id, {}).items():
        control_targets[key] = float(control_targets.get(key, 0.0)) + float(value)

    action_summaries: list[dict[str, Any]] = []
    for action in resolved["guidance_actions"]:
        action_id = str(action.get("action_id", action.get("action", ""))).strip()
        target_module = str(action.get("target_module", "global")).strip() or "global"
        if not action_id:
            continue
        action_family = str(action.get("action_family", "")).strip() or _infer_action_family(action_id)
        direction = str(action.get("direction", "")).strip() or _infer_action_direction(action_id)
        try:
            confidence = max(0.0, min(1.0, float(action.get("confidence", 0.65))))
        except (TypeError, ValueError):
            confidence = 0.65
        exact_strength = 0.45 + 0.55 * confidence
        family_strength = 0.22 + 0.38 * confidence
        target_strength = 0.18 + 0.32 * confidence

        if target_module == "03-form":
            exact_strength *= 0.58
            family_strength *= 0.72
            target_strength *= 0.68
        elif action_family == "depth":
            exact_strength *= 0.72
            family_strength *= 0.78
            target_strength *= 0.84

        effect = ACTION_EFFECTS.get(action_id, {})
        if effect:
            _apply_effect_bundle(
                module_weights=module_weights,
                parameter_shifts=resolved["parameter_shifts"],
                phase_biases=phase_biases,
                control_targets=control_targets,
                effect=effect,
                strength=exact_strength,
            )

        family_effect = ACTION_FAMILY_EFFECTS.get(action_family, {})
        if family_effect:
            _apply_effect_bundle(
                module_weights=module_weights,
                parameter_shifts=resolved["parameter_shifts"],
                phase_biases=phase_biases,
                control_targets=control_targets,
                effect=family_effect,
                strength=family_strength,
            )

        module_effect = TARGET_MODULE_EFFECTS.get(target_module, {})
        if module_effect:
            _apply_effect_bundle(
                module_weights=module_weights,
                parameter_shifts=resolved["parameter_shifts"],
                phase_biases=phase_biases,
                control_targets=control_targets,
                effect=module_effect,
                strength=target_strength,
            )

        action_summaries.append(
            {
                "action_id": action_id,
                "raw_action_id": action.get("raw_action_id"),
                "action_family": action_family,
                "direction": direction,
                "target_module": target_module,
                "source_module": action.get("source_module"),
                "confidence": confidence,
            }
        )

    resolved["module_weight_overrides"] = {
        key: max(0.25, min(2.5, float(value)))
        for key, value in module_weights.items()
    }
    resolved["phase_biases"] = {
        key: max(0.5, min(1.6, float(value)))
        for key, value in phase_biases.items()
    }
    resolved["control_targets"] = {
        key: max(-1.0, min(1.0, float(value)))
        for key, value in control_targets.items()
    }
    resolved["applied"] = {
        "style_pack": style_pack,
        "stage_id": resolved["stage_id"],
        "intent": resolved["intent"],
        "parameter_shifts": dict(resolved["parameter_shifts"]),
        "module_weight_overrides": dict(resolved["module_weight_overrides"]),
        "phase_biases": dict(resolved["phase_biases"]),
        "control_targets": dict(resolved["control_targets"]),
        "regional_directive_count": len(resolved["regional_directives"]),
        "action_count": len(action_summaries),
        "actions": action_summaries,
    }
    return resolved


def _quadrant_boxes(state: CanvasState) -> list[dict[str, Any]]:
    half_w = state.width_mm * 0.5
    half_h = state.height_mm * 0.5
    return [
        {"id": "nw", "x_mm": 0.0, "y_mm": 0.0, "width_mm": half_w, "height_mm": half_h},
        {"id": "ne", "x_mm": half_w, "y_mm": 0.0, "width_mm": half_w, "height_mm": half_h},
        {"id": "sw", "x_mm": 0.0, "y_mm": half_h, "width_mm": half_w, "height_mm": half_h},
        {"id": "se", "x_mm": half_w, "y_mm": half_h, "width_mm": half_w, "height_mm": half_h},
    ]


def _coverage_for_box(state: CanvasState, box: dict[str, Any]) -> float:
    x0 = int((float(box["x_mm"]) / max(1.0, state.width_mm)) * max(1, state.width_px))
    y0 = int((float(box["y_mm"]) / max(1.0, state.height_mm)) * max(1, state.height_px))
    x1 = int(((float(box["x_mm"]) + float(box["width_mm"])) / max(1.0, state.width_mm)) * max(1, state.width_px))
    y1 = int(((float(box["y_mm"]) + float(box["height_mm"])) / max(1.0, state.height_mm)) * max(1, state.height_px))
    x0 = max(0, min(state.width_px - 1, x0))
    y0 = max(0, min(state.height_px - 1, y0))
    x1 = max(x0 + 1, min(state.width_px, x1))
    y1 = max(y0 + 1, min(state.height_px, y1))
    return float(state.coverage[y0:y1, x0:x1].mean())


def _center_box(state: CanvasState) -> dict[str, Any]:
    return {
        "id": "center",
        "x_mm": state.width_mm * 0.25,
        "y_mm": state.height_mm * 0.25,
        "width_mm": state.width_mm * 0.5,
        "height_mm": state.height_mm * 0.5,
    }


def _horizontal_band_boxes(state: CanvasState) -> list[dict[str, Any]]:
    band_h = state.height_mm / 3.0
    return [
        {
            "id": "band-top",
            "x_mm": 0.0,
            "y_mm": 0.0,
            "width_mm": state.width_mm,
            "height_mm": band_h,
        },
        {
            "id": "band-mid",
            "x_mm": 0.0,
            "y_mm": band_h,
            "width_mm": state.width_mm,
            "height_mm": band_h,
        },
        {
            "id": "band-bottom",
            "x_mm": 0.0,
            "y_mm": band_h * 2.0,
            "width_mm": state.width_mm,
            "height_mm": max(1.0, state.height_mm - band_h * 2.0),
        },
    ]


def _centered_box_slice(
    box: dict[str, Any],
    *,
    width_fraction: float = 0.58,
    height_fraction: float = 1.0,
    suffix: str = "core",
) -> dict[str, Any]:
    width_fraction = max(0.1, min(1.0, width_fraction))
    height_fraction = max(0.1, min(1.0, height_fraction))
    width_mm = float(box["width_mm"]) * width_fraction
    height_mm = float(box["height_mm"]) * height_fraction
    return {
        "id": f'{box.get("id", "box")}-{suffix}',
        "x_mm": float(box["x_mm"]) + (float(box["width_mm"]) - width_mm) * 0.5,
        "y_mm": float(box["y_mm"]) + (float(box["height_mm"]) - height_mm) * 0.5,
        "width_mm": width_mm,
        "height_mm": height_mm,
    }


def _module_regional_plan(
    target_module: str,
    *,
    weakest: dict[str, Any],
    densest: dict[str, Any],
    center_box: dict[str, Any],
    weakest_band: dict[str, Any],
    densest_band: dict[str, Any],
    middle_band: dict[str, Any],
) -> list[tuple[dict[str, Any], str, float]]:
    if target_module == "01-balance":
        return [(weakest, "anchor", 0.46), (densest, "open_space", 0.28)]
    if target_module == "02-shape":
        return [(densest, "open_space", 0.34), (weakest, "anchor", 0.20), (center_box, "stabilize", 0.12)]
    if target_module == "03-form":
        return [(weakest_band, "stabilize", 0.22), (densest_band, "open_space", 0.14), (center_box, "anchor", 0.16), (middle_band, "stabilize", 0.08)]
    if target_module == "04-growth":
        return [(weakest, "increase_density", 0.26)]
    if target_module == "05-space":
        return [(densest, "open_space", 0.42), (weakest, "stabilize", 0.16)]
    if target_module == "08-movement":
        return [(weakest, "energize", 0.36), (center_box, "energize", 0.18)]
    if target_module == "09-dynamics":
        return [(weakest, "energize", 0.40), (center_box, "increase_density", 0.16)]
    if target_module == "10-expression":
        return [(center_box, "energize", 0.28), (weakest, "anchor", 0.16)]
    return []


def _family_regional_plan(
    family: str,
    *,
    weakest: dict[str, Any],
    densest: dict[str, Any],
    center_box: dict[str, Any],
    weakest_band: dict[str, Any],
    densest_band: dict[str, Any],
    middle_band: dict[str, Any],
) -> list[tuple[dict[str, Any], str, float]]:
    if family == "balance":
        return [(weakest, "anchor", 0.34)]
    if family == "focus":
        return [(densest, "open_space", 0.34), (center_box, "stabilize", 0.14)]
    if family == "depth":
        return [(weakest_band, "stabilize", 0.20), (densest_band, "open_space", 0.14), (center_box, "anchor", 0.14), (middle_band, "stabilize", 0.06)]
    if family in {"motion", "dynamics"}:
        return [(weakest, "energize", 0.34), (center_box, "energize", 0.16)]
    if family in {"contour", "contrast"}:
        return [(densest, "open_space", 0.28)]
    if family == "preservation":
        return [(center_box, "stabilize", 0.22)]
    if family == "expression":
        return [(center_box, "energize", 0.24)]
    if family == "framing":
        return [(densest, "open_space", 0.30), (weakest, "anchor", 0.20)]
    return []


def materialize_guidance_for_state(
    resolved: dict[str, Any] | None,
    state: CanvasState,
) -> dict[str, Any] | None:
    if not resolved:
        return None

    out = {
        key: (dict(value) if isinstance(value, dict) else list(value) if isinstance(value, list) else value)
        for key, value in resolved.items()
    }
    directives = [dict(item) for item in _safe_list(out.get("regional_directives")) if isinstance(item, dict)]
    generated: list[dict[str, Any]] = []
    territory_boxes = state.territory_boxes_with_coverage() if state.has_territories() else []
    if territory_boxes:
        role_boxes = {str(item.get("role", "")).strip(): item for item in territory_boxes}
        weakest = min(territory_boxes, key=lambda item: float(item.get("coverage", 0.0)))
        densest = max(territory_boxes, key=lambda item: float(item.get("coverage", 0.0)))
        center_box = role_boxes.get("anchor", weakest)
        counter_box = role_boxes.get("counterweight", weakest)
        form_box = role_boxes.get("form", weakest)
        reserve_box = role_boxes.get("reserve", densest)
        conduit_box = role_boxes.get("conduit", weakest)
        tension_box = role_boxes.get("tension", weakest)
        weakest_band_core = form_box
        densest_band_core = reserve_box
        middle_band_core = center_box
    else:
        quadrants = _quadrant_boxes(state)
        center_box = _center_box(state)
        horizontal_bands = _horizontal_band_boxes(state)
        quadrant_scores = [
            {
                **box,
                "coverage": _coverage_for_box(state, box),
            }
            for box in quadrants
        ]
        band_scores = [
            {
                **box,
                "coverage": _coverage_for_box(state, box),
            }
            for box in horizontal_bands
        ]
        weakest = min(quadrant_scores, key=lambda item: item["coverage"])
        densest = max(quadrant_scores, key=lambda item: item["coverage"])
        weakest_band = min(band_scores, key=lambda item: item["coverage"])
        densest_band = max(band_scores, key=lambda item: item["coverage"])
        middle_band = horizontal_bands[1]
        weakest_band_core = _centered_box_slice(weakest_band, width_fraction=0.58, height_fraction=0.92, suffix="focus")
        densest_band_core = _centered_box_slice(densest_band, width_fraction=0.58, height_fraction=0.92, suffix="focus")
        middle_band_core = _centered_box_slice(middle_band, width_fraction=0.62, height_fraction=0.92, suffix="focus")
        counter_box = weakest
        form_box = weakest_band_core
        reserve_box = densest
        conduit_box = weakest
        tension_box = weakest

    def append_box(box: dict[str, Any], bias: str, strength: float, note: str) -> None:
        payload = {
            "x_mm": round(float(box["x_mm"]), 3),
            "y_mm": round(float(box["y_mm"]), 3),
            "width_mm": round(float(box["width_mm"]), 3),
            "height_mm": round(float(box["height_mm"]), 3),
            "bias": bias,
            "strength": max(0.0, min(1.0, float(strength))),
            "note": note,
        }
        zone_id = str(box.get("zone_id", "")).strip()
        if zone_id:
            payload["zone_id"] = zone_id
            role = str(box.get("role", "")).strip()
            if role:
                payload["zone_role"] = role
        generated.append(payload)

    for action in _safe_list(out.get("guidance_actions")):
        if not isinstance(action, dict):
            continue
        action_id = str(action.get("action_id", action.get("action", ""))).strip()
        if not action_id:
            continue
        family = str(action.get("action_family", "")).strip() or _infer_action_family(action_id)
        target_module = str(action.get("target_module", "global")).strip() or "global"
        try:
            confidence = max(0.0, min(1.0, float(action.get("confidence", 0.65))))
        except (TypeError, ValueError):
            confidence = 0.65
        scale = 0.50 + 0.50 * confidence

        exact_plans: list[tuple[dict[str, Any], str, float]] = []
        if action_id in {"add_counterweight", "redistribute_weight", "add_anchor", "resolve_priority_conflicts"}:
            exact_plans = [(weakest, "anchor", 0.52)]
        elif action_id in {"increase_diagonal_stress", "align_primary_motion_vectors", "reconstruct_force_hierarchy"}:
            exact_plans = [(weakest, "energize", 0.48)]
        elif action_id in {
            "simplify_contour",
            "normalize_group_internals",
            "normalize_non_diagnostic_variation",
            "simplify_nonessential_detail",
            "crop_reframe",
        }:
            exact_plans = [(densest, "open_space", 0.44)]
        elif action_id in {
            "clarify_plane_depth_separation",
            "separate_depth_layers",
            "stabilize_overlap_order",
            "stabilize_projection_relations",
        }:
            exact_plans = [(weakest_band_core, "stabilize", 0.24), (densest_band_core, "open_space", 0.16), (center_box, "anchor", 0.16)]
        elif action_id == "reduce_conflicting_overlaps":
            exact_plans = [(densest_band_core, "open_space", 0.26), (center_box, "stabilize", 0.14)]
        elif action_id in {"strengthen_overlap", "add_bridge_accent"}:
            exact_plans = [(center_box, "increase_density", 0.34)]

        if territory_boxes:
            if action_id in {"add_counterweight", "redistribute_weight", "add_anchor", "resolve_priority_conflicts"}:
                exact_plans = [(counter_box, "anchor", 0.54), (reserve_box, "open_space", 0.18)]
            elif action_id in {
                "clarify_plane_depth_separation",
                "separate_depth_layers",
                "stabilize_overlap_order",
                "stabilize_projection_relations",
            }:
                exact_plans = [(form_box, "stabilize", 0.26), (reserve_box, "open_space", 0.18), (center_box, "anchor", 0.16)]
            elif action_id in {
                "simplify_contour",
                "normalize_group_internals",
                "normalize_non_diagnostic_variation",
                "simplify_nonessential_detail",
                "crop_reframe",
                "reduce_conflicting_overlaps",
            }:
                exact_plans = [(reserve_box, "open_space", 0.34), (form_box, "stabilize", 0.14)]
            elif action_id in {"strengthen_overlap", "add_bridge_accent"}:
                exact_plans = [(conduit_box, "increase_density", 0.28), (center_box, "stabilize", 0.10)]
            elif action_id in {"increase_diagonal_stress", "align_primary_motion_vectors", "reconstruct_force_hierarchy"}:
                exact_plans = [(tension_box, "energize", 0.42), (conduit_box, "increase_density", 0.12)]

        plans = exact_plans
        if not plans:
            plans = _family_regional_plan(
                family,
                weakest=weakest,
                densest=densest,
                center_box=center_box,
                weakest_band=weakest_band_core,
                densest_band=densest_band_core,
                middle_band=middle_band_core,
            )
        plans.extend(
            _module_regional_plan(
                target_module,
                weakest=weakest,
                densest=densest,
                center_box=center_box,
                weakest_band=weakest_band_core,
                densest_band=densest_band_core,
                middle_band=middle_band_core,
            )
        )

        if territory_boxes:
            if family == "balance" or target_module == "01-balance":
                plans.extend([(counter_box, "anchor", 0.18), (reserve_box, "open_space", 0.14)])
            if family == "depth" or target_module == "03-form":
                plans.extend([(form_box, "stabilize", 0.14), (reserve_box, "open_space", 0.10), (center_box, "anchor", 0.08)])
            if family in {"focus", "contour", "contrast"} or target_module in {"02-shape", "05-space"}:
                plans.extend([(reserve_box, "open_space", 0.14), (form_box, "stabilize", 0.08)])
            if family in {"motion", "dynamics"} or target_module in {"08-movement", "09-dynamics"}:
                plans.extend([(tension_box, "energize", 0.14), (conduit_box, "increase_density", 0.08)])

        for box, bias, strength, in plans:
            append_box(box, bias, strength * scale, action_id)

    directives.extend(generated)
    out["regional_directives"] = directives
    applied = _safe_dict(out.get("applied"))
    applied["regional_directive_count"] = len(directives)
    applied["generated_regional_directives"] = len(generated)
    out["applied"] = applied
    return out


def apply_guidance_to_config(config: EngineConfig, resolved: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not resolved:
        return []

    shifts = _safe_dict(resolved.get("parameter_shifts"))
    applied: list[dict[str, Any]] = []

    before_bias = float(config.order_chaos_bias)
    after_bias = max(0.0, min(1.0, before_bias + float(shifts.get("order_chaos_bias_shift", 0.0))))
    if after_bias != before_bias:
        object.__setattr__(config, "order_chaos_bias", round(after_bias, 4))
        applied.append({"kind": "parameter_shift", "parameter": "order_chaos_bias", "before": before_bias, "after": after_bias})

    before_props = int(config.proposals_per_agent)
    after_props = max(1, min(24, before_props + int(shifts.get("proposals_per_agent_shift", 0))))
    if after_props != before_props:
        object.__setattr__(config, "proposals_per_agent", after_props)
        applied.append({"kind": "parameter_shift", "parameter": "proposals_per_agent", "before": before_props, "after": after_props})

    before_commits = int(config.commits_per_turn)
    after_commits = max(1, min(6, before_commits + int(shifts.get("commits_per_turn_shift", 0))))
    if after_commits != before_commits:
        object.__setattr__(config, "commits_per_turn", after_commits)
        applied.append({"kind": "parameter_shift", "parameter": "commits_per_turn", "before": before_commits, "after": after_commits})

    if resolved.get("module_weight_overrides"):
        applied.append({"kind": "module_weight_overrides", "overrides": dict(resolved["module_weight_overrides"])})
    if resolved.get("phase_biases"):
        applied.append({"kind": "phase_biases", "biases": dict(resolved["phase_biases"])})
    if resolved.get("control_targets"):
        applied.append({"kind": "control_targets", "controls": dict(resolved["control_targets"])})
    if resolved.get("regional_directives"):
        applied.append({"kind": "regional_directives", "count": len(resolved["regional_directives"])})
    if resolved.get("guidance_actions"):
        applied.append({"kind": "guidance_actions", "count": len(resolved["guidance_actions"])})
    return applied
