from __future__ import annotations

from dataclasses import dataclass, field

from .config import Faction

Point = tuple[float, float]


@dataclass
class Stroke:
    points: list[Point]
    width_mm: float
    intensity: float
    agent_name: str
    faction: Faction
    stratum: str = "field"
    turn: int = 0
    score: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class StrokeProposal:
    stroke: Stroke
    agent_score_hint: float = 0.0


@dataclass
class TurnLog:
    turn: int
    phase: str
    mode_faction: Faction
    proposal_count: int
    committed_count: int
    top_score: float
    proposals_by_agent: dict[str, int] = field(default_factory=dict)
    committed_by_agent: dict[str, int] = field(default_factory=dict)
