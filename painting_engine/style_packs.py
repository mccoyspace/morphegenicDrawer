from __future__ import annotations

from .agents import (
    AttractorGestureAgent,
    BaseAgent,
    DLAAgent,
    DisruptorAgent,
    DifferentialGrowthAgent,
    EdenAccretionAgent,
    FieldContourAgent,
    FlowAdvectionAgent,
    GestureAgent,
    PhyllotaxisAnchorAgent,
    PhysarumAgent,
    RDContourAgent,
    StructureAgent,
    TransitionFieldAgent,
    VenationAgent,
)
from .config import EngineConfig

STYLE_PACK_CHOICES: tuple[str, ...] = (
    "classic",
    "triad-v1",
    "network-v1",
    "hybrid-v1",
    "territorial-v1",
    "scalar-v1",
    "accretion-v1",
    "phyllotaxis-v1",
    "advection-v1",
    "transitions-v1",
)

STYLE_PACK_DEFAULTS: dict[str, dict[str, float | int]] = {
    "territorial-v1": {
        "zone_count": 7,
        "zone_relax_iterations": 3,
        "zone_blend": 0.58,
    },
    "scalar-v1": {
        "zone_count": 8,
        "zone_relax_iterations": 3,
        "zone_blend": 0.62,
    },
    "accretion-v1": {
        "zone_count": 8,
        "zone_relax_iterations": 3,
        "zone_blend": 0.60,
    },
    "phyllotaxis-v1": {
        "zone_count": 8,
        "zone_relax_iterations": 3,
        "zone_blend": 0.57,
    },
    "advection-v1": {
        "zone_count": 8,
        "zone_relax_iterations": 3,
        "zone_blend": 0.61,
    },
    "transitions-v1": {
        "zone_count": 9,
        "zone_relax_iterations": 3,
        "zone_blend": 0.63,
    },
}


def apply_style_pack_defaults(style_pack: str, config: EngineConfig) -> None:
    defaults = STYLE_PACK_DEFAULTS.get(style_pack, {})
    if not defaults:
        return
    if int(getattr(config, "zone_count", 0) or 0) <= 0 and "zone_count" in defaults:
        object.__setattr__(config, "zone_count", int(defaults["zone_count"]))
    if int(getattr(config, "zone_relax_iterations", 0) or 0) <= 0 and "zone_relax_iterations" in defaults:
        object.__setattr__(config, "zone_relax_iterations", int(defaults["zone_relax_iterations"]))
    if float(getattr(config, "zone_blend", 0.0) or 0.0) <= 0.0 and "zone_blend" in defaults:
        object.__setattr__(config, "zone_blend", float(defaults["zone_blend"]))


def build_agents(style_pack: str, config: EngineConfig) -> list[BaseAgent]:
    if style_pack == "triad-v1":
        return [
            VenationAgent(name="venation", faction="order", config=config),
            RDContourAgent(name="rd_contour", faction="neutral", config=config),
            AttractorGestureAgent(name="attractor", faction="chaos", config=config),
        ]
    if style_pack == "network-v1":
        return [
            DifferentialGrowthAgent(name="differential", faction="order", config=config),
            PhysarumAgent(name="physarum", faction="neutral", config=config),
            AttractorGestureAgent(name="attractor", faction="chaos", config=config),
        ]
    if style_pack == "hybrid-v1":
        return [
            VenationAgent(name="venation", faction="order", config=config),
            DifferentialGrowthAgent(name="differential", faction="order", config=config),
            RDContourAgent(name="rd_contour", faction="neutral", config=config),
            PhysarumAgent(name="physarum", faction="neutral", config=config),
            AttractorGestureAgent(name="attractor", faction="chaos", config=config),
            DisruptorAgent(name="disruptor", faction="chaos", config=config),
        ]
    if style_pack == "territorial-v1":
        return [
            VenationAgent(name="venation", faction="order", config=config),
            DifferentialGrowthAgent(name="differential", faction="order", config=config),
            RDContourAgent(name="rd_contour", faction="neutral", config=config),
            PhysarumAgent(name="physarum", faction="neutral", config=config),
            AttractorGestureAgent(name="attractor", faction="chaos", config=config),
            DisruptorAgent(name="disruptor", faction="chaos", config=config),
        ]
    if style_pack == "scalar-v1":
        return [
            StructureAgent(name="structure", faction="order", config=config),
            VenationAgent(name="venation", faction="order", config=config),
            DifferentialGrowthAgent(name="differential", faction="order", config=config),
            FieldContourAgent(name="field_contour", faction="order", config=config),
            PhysarumAgent(name="physarum", faction="neutral", config=config),
            GestureAgent(name="gesture", faction="chaos", config=config),
        ]
    if style_pack == "accretion-v1":
        return [
            StructureAgent(name="structure", faction="order", config=config),
            EdenAccretionAgent(name="eden", faction="order", config=config),
            FieldContourAgent(name="field_contour", faction="neutral", config=config),
            PhysarumAgent(name="physarum", faction="neutral", config=config),
            DLAAgent(name="dla", faction="chaos", config=config),
            DisruptorAgent(name="disruptor", faction="chaos", config=config),
        ]
    if style_pack == "phyllotaxis-v1":
        return [
            StructureAgent(name="structure", faction="order", config=config),
            PhyllotaxisAnchorAgent(name="phyllotaxis", faction="order", config=config),
            VenationAgent(name="venation", faction="order", config=config),
            FieldContourAgent(name="field_contour", faction="neutral", config=config),
            GestureAgent(name="gesture", faction="neutral", config=config),
            DisruptorAgent(name="disruptor", faction="chaos", config=config),
        ]
    if style_pack == "advection-v1":
        return [
            StructureAgent(name="structure", faction="order", config=config),
            FlowAdvectionAgent(name="flow_advection", faction="neutral", config=config),
            FieldContourAgent(name="field_contour", faction="neutral", config=config),
            PhysarumAgent(name="physarum", faction="neutral", config=config),
            GestureAgent(name="gesture", faction="neutral", config=config),
            DisruptorAgent(name="disruptor", faction="chaos", config=config),
        ]
    if style_pack == "transitions-v1":
        return [
            StructureAgent(name="structure", faction="order", config=config),
            TransitionFieldAgent(name="transition_field", faction="neutral", config=config),
            FieldContourAgent(name="field_contour", faction="neutral", config=config),
            FlowAdvectionAgent(name="flow_advection", faction="neutral", config=config),
            PhysarumAgent(name="physarum", faction="neutral", config=config),
            DisruptorAgent(name="disruptor", faction="chaos", config=config),
        ]

    return [
        StructureAgent(name="structure", faction="order", config=config),
        GestureAgent(name="gesture", faction="neutral", config=config),
        DisruptorAgent(name="disruptor", faction="chaos", config=config),
    ]


def phase_for_turn(style_pack: str, turn: int, total_turns: int) -> str:
    if style_pack == "classic":
        return "grow"

    ratio = turn / max(1, total_turns)
    if style_pack == "network-v1":
        if ratio <= 0.22:
            return "seed"
        if ratio <= 0.74:
            return "grow"
        if ratio <= 0.92:
            return "disrupt"
        return "resolve"
    if style_pack == "territorial-v1":
        if ratio <= 0.22:
            return "seed"
        if ratio <= 0.78:
            return "grow"
        if ratio <= 0.88:
            return "disrupt"
        return "resolve"
    if style_pack == "scalar-v1":
        if ratio <= 0.20:
            return "seed"
        if ratio <= 0.80:
            return "grow"
        if ratio <= 0.90:
            return "disrupt"
        return "resolve"
    if style_pack == "accretion-v1":
        if ratio <= 0.22:
            return "seed"
        if ratio <= 0.78:
            return "grow"
        if ratio <= 0.90:
            return "disrupt"
        return "resolve"
    if style_pack == "phyllotaxis-v1":
        if ratio <= 0.24:
            return "seed"
        if ratio <= 0.76:
            return "grow"
        if ratio <= 0.90:
            return "disrupt"
        return "resolve"
    if style_pack == "advection-v1":
        if ratio <= 0.20:
            return "seed"
        if ratio <= 0.78:
            return "grow"
        if ratio <= 0.92:
            return "disrupt"
        return "resolve"
    if style_pack == "transitions-v1":
        if ratio <= 0.22:
            return "seed"
        if ratio <= 0.76:
            return "grow"
        if ratio <= 0.92:
            return "disrupt"
        return "resolve"

    if ratio <= 0.18:
        return "seed"
    if ratio <= 0.68:
        return "grow"
    if ratio <= 0.88:
        return "disrupt"
    return "resolve"
