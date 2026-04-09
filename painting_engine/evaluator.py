from __future__ import annotations

import math

from .config import EngineConfig, Faction
from .state import CanvasState
from .types import Stroke


class ProposalEvaluator:
    """Scores proposals with both faction-local and global style objectives."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config

    def score(self, stroke: Stroke, state: CanvasState, active_faction: Faction) -> tuple[float, dict[str, float]]:
        f = state.stroke_features(stroke)

        coverage = f.coverage_mean
        uncovered = 1.0 - coverage
        tension = f.tension_mean
        novelty = f.age_mean
        alignment = f.alignment_mean
        dominance = f.dominance_mean
        overlap_penalty = max(0.0, coverage - 0.83)

        # Contested-space terms are inspired by board-game front lines.
        order_frontier = 0.5 * (1.0 - dominance)
        chaos_frontier = 0.5 * (1.0 + dominance)

        order_u = (
            0.25 * alignment
            + 0.22 * uncovered
            + 0.17 * (1.0 - f.length_norm)
            + 0.20 * order_frontier
            + 0.16 * novelty
        )

        chaos_u = (
            0.24 * (1.0 - alignment)
            + 0.24 * tension
            + 0.20 * coverage
            + 0.18 * chaos_frontier
            + 0.14 * novelty
        )

        blend = (1.0 - self.config.order_chaos_bias) * order_u + self.config.order_chaos_bias * chaos_u

        if active_faction == "order":
            actor = order_u
        elif active_faction == "chaos":
            actor = chaos_u
        else:
            actor = blend

        # Neutral agents can bridge phases; opposite-faction moves are discounted on non-neutral turns.
        if stroke.faction == "neutral":
            actor = 0.5 * actor + 0.5 * blend
        elif active_faction != "neutral" and stroke.faction != active_faction:
            actor *= 0.55

        final = 0.65 * actor + 0.35 * blend - 0.30 * overlap_penalty
        midpoint = stroke.points[len(stroke.points) // 2] if stroke.points else (0.0, 0.0)
        guidance_density, guidance_order, guidance_energy = state.sample_guidance(midpoint)
        controls = state.sample_control_profile(midpoint)
        zone_module_bias = state.sample_zone_module_bias(midpoint, stroke.agent_name)
        zone_boundary = state.sample_zone_boundary_proximity(midpoint)
        zone_permeability = state.sample_zone_permeability(midpoint)
        zone_role = state.sample_zone_role(midpoint)
        orient = state.sample_orientation(midpoint)
        orientation_support = max(0.0, min(1.0, math.hypot(orient[0], orient[1])))
        structure_bridge = max(0.0, 1.0 - abs(coverage - 0.12) / 0.16)
        low_coverage_penalty = max(0.0, min(1.0, (0.03 - coverage) / 0.03))
        center_x = abs((midpoint[0] / max(1.0, state.width_mm)) - 0.5)
        center_lane = max(0.0, 1.0 - center_x / 0.35)
        form_discipline = max(
            0.0,
            0.42 * controls["continuity"]
            + 0.34 * controls["openness"]
            + 0.24 * controls["anchoring"]
            - 0.28 * controls["gesture_energy"]
            - 0.24 * controls["directional_stress"]
            - 0.18 * controls["overlap"],
        )
        if active_faction == "order":
            final += (
                0.06 * guidance_density
                + 0.06 * guidance_order
                - 0.03 * guidance_energy
                + 0.07 * controls["anchoring"]
                + 0.05 * controls["continuity"]
                + 0.04 * controls["openness"]
                - 0.03 * controls["directional_stress"]
                + 0.05 * form_discipline
                + form_discipline
                * (
                    0.02 * structure_bridge
                    + 0.01 * orientation_support
                    + 0.01 * center_lane
                    - 0.03 * low_coverage_penalty
                )
            )
        elif active_faction == "chaos":
            final += (
                0.06 * guidance_density
                + 0.06 * guidance_energy
                - 0.03 * guidance_order
                + 0.07 * controls["directional_stress"]
                + 0.05 * controls["gesture_energy"]
                + 0.03 * controls["scale"]
                - 0.03 * controls["anchoring"]
                - 0.08 * form_discipline
                - form_discipline * (0.01 * structure_bridge + 0.01 * center_lane)
            )
        else:
            final += (
                0.05 * guidance_density
                + 0.02 * guidance_order
                + 0.02 * guidance_energy
                + 0.03 * controls["density"]
                + 0.03 * controls["overlap"]
                + 0.03 * controls["continuity"]
                + 0.02 * controls["openness"]
                + 0.03 * form_discipline
                + form_discipline
                * (
                    0.01 * structure_bridge
                    + 0.005 * orientation_support
                    + 0.01 * center_lane
                    - 0.02 * low_coverage_penalty
                )
            )

        final += 0.14 * (zone_module_bias - 1.0)

        if zone_boundary > 0.0:
            low_perm = max(0.0, min(1.0, (0.45 - zone_permeability) / 0.25))
            high_perm = max(0.0, min(1.0, (zone_permeability - 0.5) / 0.25))

            if stroke.agent_name in {"differential", "rd_contour"}:
                if zone_role in {"form", "anchor"}:
                    final += zone_boundary * (0.11 * low_perm + 0.03)
                elif zone_role == "conduit":
                    final += zone_boundary * (0.08 * high_perm + 0.02)
                elif zone_role == "reserve":
                    final -= zone_boundary * 0.04
            elif stroke.agent_name == "eden":
                if zone_role in {"form", "anchor", "counterweight"}:
                    final += zone_boundary * (0.13 * low_perm + 0.04)
                elif zone_role == "conduit":
                    final += zone_boundary * 0.03
                elif zone_role == "reserve":
                    final -= zone_boundary * (0.08 * low_perm + 0.03)
            elif stroke.agent_name == "dla":
                if zone_role in {"conduit", "field", "tension"}:
                    final += zone_boundary * (0.11 * high_perm + 0.03)
                elif zone_role == "counterweight":
                    final += zone_boundary * 0.03
                elif zone_role in {"anchor", "reserve"}:
                    final -= zone_boundary * (0.10 * low_perm + 0.03)
            elif stroke.agent_name == "field_contour":
                if zone_role in {"form", "anchor"}:
                    final += zone_boundary * (0.13 * low_perm + 0.04)
                elif zone_role == "conduit":
                    final += zone_boundary * (0.09 * high_perm + 0.03)
                elif zone_role == "reserve":
                    final -= zone_boundary * 0.02
            elif stroke.agent_name == "phyllotaxis":
                if zone_role in {"anchor", "counterweight"}:
                    final += zone_boundary * (0.14 * low_perm + 0.04)
                elif zone_role == "form":
                    final += zone_boundary * (0.08 * low_perm + 0.03)
                elif zone_role == "reserve":
                    final -= zone_boundary * (0.10 * low_perm + 0.03)
            elif stroke.agent_name == "flow_advection":
                if zone_role in {"conduit", "tension"}:
                    final += zone_boundary * (0.12 * high_perm + 0.04)
                elif zone_role == "field":
                    final += zone_boundary * (0.09 * high_perm + 0.03)
                elif zone_role == "form":
                    final += zone_boundary * (0.05 * low_perm + 0.02)
                elif zone_role == "reserve":
                    final -= zone_boundary * (0.11 * low_perm + 0.04)
            elif stroke.agent_name == "transition_field":
                if zone_role in {"form", "anchor"}:
                    final += zone_boundary * (0.12 * low_perm + 0.04)
                elif zone_role in {"tension", "conduit"}:
                    final += zone_boundary * (0.10 * high_perm + 0.03)
                elif zone_role == "field":
                    final += zone_boundary * (0.08 * high_perm + 0.03)
                elif zone_role == "reserve":
                    final -= zone_boundary * (0.12 * low_perm + 0.04)
            elif stroke.agent_name == "venation":
                if zone_role in {"anchor", "counterweight"}:
                    final += zone_boundary * (0.09 * low_perm + 0.03)
                elif zone_role == "reserve":
                    final -= zone_boundary * 0.04
            elif stroke.agent_name == "physarum":
                if zone_role in {"conduit", "field", "tension"}:
                    final += zone_boundary * (0.10 * high_perm + 0.03)
                elif zone_role in {"reserve", "anchor"}:
                    final -= zone_boundary * (0.08 * low_perm + 0.02)
            elif stroke.agent_name in {"attractor", "disruptor"}:
                if zone_role in {"reserve", "anchor"}:
                    final -= zone_boundary * (0.12 * low_perm + 0.03)
                elif zone_role == "tension":
                    final += zone_boundary * (0.06 * high_perm + 0.02)

        if zone_role in {"reserve", "anchor"} and stroke.agent_name in {"attractor", "disruptor"}:
            final -= 0.10
        elif zone_role == "form" and stroke.agent_name in {"differential", "rd_contour", "field_contour", "eden"}:
            final += 0.08
        elif zone_role == "anchor" and stroke.agent_name in {"field_contour", "eden", "phyllotaxis"}:
            final += 0.06
        elif zone_role == "counterweight" and stroke.agent_name == "phyllotaxis":
            final += 0.07
        elif zone_role == "field" and stroke.agent_name == "flow_advection":
            final += 0.07
        elif zone_role == "field" and stroke.agent_name == "transition_field":
            final += 0.07
        elif zone_role == "form" and stroke.agent_name == "transition_field":
            final += 0.07
        elif zone_role == "anchor" and stroke.agent_name == "transition_field":
            final += 0.05
        elif zone_role == "conduit" and stroke.agent_name == "flow_advection":
            final += 0.08
        elif zone_role == "conduit" and stroke.agent_name == "transition_field":
            final += 0.06
        elif zone_role == "tension" and stroke.agent_name == "flow_advection":
            final += 0.08
        elif zone_role == "tension" and stroke.agent_name == "transition_field":
            final += 0.06
        elif zone_role == "conduit" and stroke.agent_name in {"physarum", "differential", "rd_contour", "field_contour", "dla"}:
            final += 0.06
        elif zone_role == "field" and stroke.agent_name in {"physarum", "dla"}:
            final += 0.05
        elif zone_role == "tension" and stroke.agent_name == "dla":
            final += 0.06

        metrics = {
            "final": final,
            "order_u": order_u,
            "chaos_u": chaos_u,
            "blend": blend,
            "coverage": coverage,
            "tension": tension,
            "novelty": novelty,
            "alignment": alignment,
            "dominance": dominance,
            "length_norm": f.length_norm,
            "overlap_penalty": overlap_penalty,
            "guidance_density": guidance_density,
            "guidance_order": guidance_order,
            "guidance_energy": guidance_energy,
            "control_density": controls["density"],
            "control_openness": controls["openness"],
            "control_anchoring": controls["anchoring"],
            "control_branching": controls["branching"],
            "control_continuity": controls["continuity"],
            "control_overlap": controls["overlap"],
            "control_directional_stress": controls["directional_stress"],
            "control_scale": controls["scale"],
            "control_gesture_energy": controls["gesture_energy"],
            "zone_module_bias": zone_module_bias,
            "zone_boundary": zone_boundary,
            "zone_permeability": zone_permeability,
            "structure_bridge": structure_bridge,
            "orientation_support": orientation_support,
            "center_lane": center_lane,
            "low_coverage_penalty": low_coverage_penalty,
            "form_discipline": form_discipline,
        }
        return final, metrics
