from __future__ import annotations

from collections.abc import Callable, Iterator

from .agents import BaseAgent
from .config import EngineConfig, Faction
from .evaluator import ProposalEvaluator
from .geometry import distance
from .guidance import default_stratum_for_agent
from .randomness import LocalRandom, RandomLike
from .state import CanvasState
from .types import Stroke, TurnLog


class TurnScheduler:
    def __init__(
        self,
        config: EngineConfig,
        agents: list[BaseAgent],
        evaluator: ProposalEvaluator,
        rng: RandomLike | None = None,
        before_turn_hook: Callable[[CanvasState, int], None] | None = None,
        phase_fn: Callable[[int, int], str] | None = None,
        agent_weight_overrides: dict[str, float] | None = None,
        phase_biases: dict[str, float] | None = None,
        frozen_strata: set[str] | None = None,
    ) -> None:
        self.config = config
        self.agents = agents
        self.evaluator = evaluator
        self.rng = rng or LocalRandom(config.seed)
        self.before_turn_hook = before_turn_hook
        self.phase_fn = phase_fn
        self.agent_weight_overrides = dict(agent_weight_overrides or {})
        self.phase_biases = dict(phase_biases or {})
        self.frozen_strata = {str(item).strip() for item in (frozen_strata or set()) if str(item).strip()}

    def _active_faction(self, turn: int) -> Faction:
        if self.config.mode == "collaborative":
            return "neutral"
        return "order" if turn % 2 == 1 else "chaos"

    def _agent_is_eligible(self, agent: BaseAgent, active_faction: Faction) -> bool:
        if self.config.mode == "collaborative":
            return True
        return agent.faction == "neutral" or agent.faction == active_faction

    def _too_close(self, candidate: Stroke, selected: list[Stroke], min_dist: float) -> bool:
        if not selected:
            return False

        c0 = candidate.points[0]
        c1 = candidate.points[-1]
        cm = self._stroke_midpoint(candidate)
        for stroke in selected:
            s0 = stroke.points[0]
            s1 = stroke.points[-1]
            sm = self._stroke_midpoint(stroke)
            if min(
                distance(c0, s0),
                distance(c0, s1),
                distance(c1, s0),
                distance(c1, s1),
                distance(cm, sm),
            ) < min_dist:
                return True
        return False

    def _stroke_midpoint(self, stroke: Stroke) -> tuple[float, float]:
        if not stroke.points:
            return (0.0, 0.0)
        idx = len(stroke.points) // 2
        return stroke.points[idx]

    def _closest_distance(self, candidate: Stroke, selected: list[Stroke]) -> float:
        c0 = candidate.points[0]
        c1 = candidate.points[-1]
        cm = self._stroke_midpoint(candidate)
        best = 1e9
        for stroke in selected:
            s0 = stroke.points[0]
            s1 = stroke.points[-1]
            sm = self._stroke_midpoint(stroke)
            best = min(
                best,
                distance(c0, s0),
                distance(c0, s1),
                distance(c1, s0),
                distance(c1, s1),
                distance(cm, sm),
            )
        return best

    def _allow_cluster(
        self,
        candidate: Stroke,
        selected: list[Stroke],
        min_dist: float,
        cluster_used: int,
        cluster_budget: int,
    ) -> bool:
        if cluster_used >= cluster_budget:
            return False
        if not selected or len(candidate.points) < 2:
            return False

        m = candidate.metrics
        overlap_penalty = float(m.get("overlap_penalty", 0.0))
        if overlap_penalty > 0.30:
            return False

        nearest = self._closest_distance(candidate, selected)
        lower = self.config.brush_width_mm * 0.6
        upper = min_dist * 0.82
        if not (lower <= nearest <= upper):
            return False

        leader = selected[0].score if selected else candidate.score
        if leader > 0.0 and candidate.score < leader * 0.75:
            return False

        return True

    def iter_turns(
        self,
        state: CanvasState,
        turns: int | None = None,
        *,
        start_turn: int = 1,
        schedule_total_turns: int | None = None,
    ) -> Iterator[tuple[TurnLog, list[Stroke]]]:
        run_turns = turns or self.config.turns
        total_turns = max(run_turns, schedule_total_turns or run_turns)

        for turn in range(start_turn, start_turn + run_turns):
            state.turn = turn
            state.refresh_analysis_maps()
            if self.before_turn_hook is not None:
                self.before_turn_hook(state, turn)
            active = self._active_faction(turn)
            phase = self.phase_fn(turn, total_turns) if self.phase_fn is not None else "grow"

            proposals: list[Stroke] = []
            proposals_by_agent: dict[str, int] = {}
            for agent in self.agents:
                if not self._agent_is_eligible(agent, active):
                    continue
                if default_stratum_for_agent(agent.name, phase=phase) in self.frozen_strata:
                    continue
                base_weight = float(agent.phase_weight(phase, turn, total_turns))
                phase_bias = float(self.phase_biases.get(phase, 1.0))
                guide_weight = float(self.agent_weight_overrides.get(agent.name, 1.0))
                weight = max(0.0, min(2.5, base_weight * guide_weight * phase_bias))
                proposal_count = int(round(self.config.proposals_per_agent * weight))
                if weight > 0.0 and proposal_count == 0:
                    proposal_count = 1
                if proposal_count <= 0:
                    continue
                generated = agent.propose(state, proposal_count, self.rng)
                proposals_by_agent[agent.name] = proposals_by_agent.get(agent.name, 0) + len(generated)
                proposals.extend(generated)

            scored: list[Stroke] = []
            for stroke in proposals:
                score, metrics = self.evaluator.score(stroke, state, active)
                stroke.score = score
                stroke.metrics = metrics
                scored.append(stroke)

            scored.sort(key=lambda s: s.score, reverse=True)

            selected: list[Stroke] = []
            committed_by_agent: dict[str, int] = {}
            min_dist = self.config.brush_width_mm * 3.5
            cluster_budget = max(1, self.config.commits_per_turn - 1)
            cluster_used = 0
            for stroke in scored:
                if len(selected) >= self.config.commits_per_turn:
                    break
                if self._too_close(stroke, selected, min_dist=min_dist):
                    if not self._allow_cluster(
                        stroke,
                        selected,
                        min_dist=min_dist,
                        cluster_used=cluster_used,
                        cluster_budget=cluster_budget,
                    ):
                        continue
                    cluster_used += 1
                selected.append(stroke)
                committed_by_agent[stroke.agent_name] = committed_by_agent.get(stroke.agent_name, 0) + 1

            # If spacing rules filtered too aggressively, backfill with top strokes.
            if len(selected) < self.config.commits_per_turn:
                for stroke in scored:
                    if stroke in selected:
                        continue
                    selected.append(stroke)
                    committed_by_agent[stroke.agent_name] = committed_by_agent.get(stroke.agent_name, 0) + 1
                    if len(selected) >= self.config.commits_per_turn:
                        break

            for stroke in selected:
                if not str(stroke.stratum).strip() or stroke.stratum == "field":
                    stroke.stratum = default_stratum_for_agent(stroke.agent_name, phase=phase)
                state.apply_stroke(stroke)

            top_score = scored[0].score if scored else 0.0
            log = TurnLog(
                turn=turn,
                phase=phase,
                mode_faction=active,
                proposal_count=len(scored),
                committed_count=len(selected),
                top_score=top_score,
                proposals_by_agent=proposals_by_agent,
                committed_by_agent=committed_by_agent,
            )
            yield log, selected

    def run(
        self,
        state: CanvasState,
        turns: int | None = None,
        *,
        start_turn: int = 1,
        schedule_total_turns: int | None = None,
    ) -> list[TurnLog]:
        logs: list[TurnLog] = []
        for log, _selected in self.iter_turns(
            state,
            turns=turns,
            start_turn=start_turn,
            schedule_total_turns=schedule_total_turns,
        ):
            logs.append(log)
        return logs
