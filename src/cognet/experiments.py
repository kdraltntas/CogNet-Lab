"""Deterministic planning, isolated execution, and post-diagnosis scoring."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from .actr import RetrievalStatus
from .agent import DiagnosticRun, ProductionRule, TraceEvent, diagnose_actr, diagnose_baseline
from .config import ACTRConfig
from .histories import (
    CUE_ASSIGNMENTS,
    FACTORIAL_AGES,
    PROFILE_AGES,
    AmbiguityPair,
    Condition,
    build_history,
)
from .memory import HistoricalEpisode
from .network import FaultType, NetworkObservation
from .scenarios import EVALUATION_SCENARIOS


class Experiment(StrEnum):
    PROFILES = "B"
    FACTORIAL = "C"


class OutcomeCategory(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    UNRESOLVED = "unresolved"


class ExperienceAlignment(StrEnum):
    RELEVANT = "relevant"
    MISLEADING = "misleading"


@dataclass(frozen=True, slots=True)
class RunPlan:
    experiment: Experiment
    condition: Condition
    scenario_id: str
    budget: int

    @property
    def run_id(self) -> str:
        return f"{self.experiment}-{self.condition}-{self.scenario_id}-b{self.budget}"


@dataclass(frozen=True, slots=True)
class RunResult:
    plan: RunPlan
    config: ACTRConfig
    ground_truth: FaultType
    diagnosis: FaultType | None
    outcome: OutcomeCategory
    ambiguity_pair: AmbiguityPair | None
    target_fault: FaultType | None
    experience_alignment: ExperienceAlignment | None
    first_retrieval_alignment: ExperienceAlignment | None
    diagnostic_tests: int
    successful_retrieval_latencies_s: tuple[float, ...] | None
    failed_retrieval_latencies_s: tuple[float, ...] | None
    modeled_cognitive_time_s: float
    incorrect_hypotheses: int
    historical_episodes: tuple[HistoricalEpisode, ...]
    trace: tuple[TraceEvent, ...]


_SCENARIOS = {case.scenario_id: case for case in EVALUATION_SCENARIOS}
_BUDGETS = (1, 2)


def plan_runs() -> tuple[RunPlan, ...]:
    """Enumerate the approved B and C plans without evaluating any case."""
    cases = EVALUATION_SCENARIOS
    ambiguous = tuple(case for case in cases if CUE_ASSIGNMENTS[case.observation.symptom].pair)
    return tuple(
        RunPlan(experiment, condition, case.scenario_id, budget)
        for experiment, conditions, fixtures in (
            (Experiment.PROFILES, (Condition.BASELINE, *PROFILE_AGES), cases),
            (Experiment.FACTORIAL, FACTORIAL_AGES, ambiguous),
        )
        for condition in conditions
        for case in fixtures
        for budget in _BUDGETS
    )


def _alignment(fault: str | None, truth: FaultType) -> ExperienceAlignment | None:
    if fault is None:
        return None
    return ExperienceAlignment.RELEVANT if fault == truth else ExperienceAlignment.MISLEADING


def score_diagnosis(
    plan: RunPlan,
    run: DiagnosticRun,
    ground_truth: FaultType,
    observation: NetworkObservation,
    episodes: tuple[HistoricalEpisode, ...] = (),
) -> RunResult:
    """Read evaluator labels only after the diagnosis is complete."""
    diagnosis = run.outcome.diagnosis
    if diagnosis is None:
        outcome = OutcomeCategory.UNRESOLVED
    elif diagnosis == ground_truth:
        outcome = OutcomeCategory.CORRECT
    else:
        outcome = OutcomeCategory.INCORRECT

    assignment = CUE_ASSIGNMENTS[observation.symptom]
    target = None if plan.condition is Condition.BASELINE else assignment.primary
    retrievals = tuple(event.retrieval for event in run.trace if event.retrieval is not None)
    first_chunk = retrievals[0].chunk if retrievals else None
    successful = failed = None
    if plan.condition is not Condition.BASELINE:
        successful = tuple(r.latency for r in retrievals if r.status is RetrievalStatus.SUCCESS)
        failed = tuple(r.latency for r in retrievals if r.status is RetrievalStatus.FAILURE)

    return RunResult(
        plan=plan,
        config=run.config,
        ground_truth=ground_truth,
        diagnosis=diagnosis,
        outcome=outcome,
        ambiguity_pair=assignment.pair,
        target_fault=target,
        experience_alignment=_alignment(target, ground_truth),
        first_retrieval_alignment=_alignment(first_chunk.fault_type if first_chunk else None, ground_truth),
        diagnostic_tests=sum(event.rule is ProductionRule.REQUEST_TEST for event in run.trace),
        successful_retrieval_latencies_s=successful,
        failed_retrieval_latencies_s=failed,
        modeled_cognitive_time_s=run.working_memory.modeled_time,
        incorrect_hypotheses=sum(
            event.proposed_hypothesis is not None and event.proposed_hypothesis != ground_truth
            for event in run.trace
        ),
        historical_episodes=episodes,
        trace=run.trace,
    )


def execute_runs(
    plans: Iterable[RunPlan], config: ACTRConfig = ACTRConfig()
) -> tuple[RunResult, ...]:
    """Execute only the supplied runs, in stable order, with fresh state per run."""
    requested = tuple(plans)
    if len(set(requested)) != len(requested):
        raise ValueError("run plans must have unique IDs")
    if not set(requested).issubset(plan_runs()):
        raise ValueError("execution requires approved run plans")

    results = []
    for plan in sorted(requested, key=lambda item: item.run_id):
        case = _SCENARIOS[plan.scenario_id]
        view = case.network_view()
        episodes = ()
        if plan.condition is Condition.BASELINE:
            run = diagnose_baseline(view, plan.budget, config)
        else:
            memory = build_history(view.observation, plan.condition, config)
            episodes = memory.episodes
            run = diagnose_actr(view, memory, plan.budget, config)
        results.append(score_diagnosis(plan, run, case.ground_truth, view.observation, episodes))
    return tuple(results)
