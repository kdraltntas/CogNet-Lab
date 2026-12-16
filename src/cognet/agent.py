"""Deterministic diagnostic productions shared by the ACT-R agent and baseline."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum

from .actr import CandidateActivation, RetrievalResult, RetrievalStatus, retrieve_with_diagnostics
from .config import ACTRConfig
from .memory import EpisodicMemory, ExperienceChunk, HistoricalEpisode, RetrievalCue
from .network import (
    INSPECTION_FOR_FAULT,
    PLAUSIBLE_FAULTS,
    DiagnosticAction,
    DiagnosticEvidence,
    EvidenceStatus,
    FaultType,
    InspectionResult,
    NetworkObservation,
    NetworkView,
    interpret_evidence,
)


class RunMode(StrEnum):
    EVALUATION = "evaluation"
    LEARNING = "learning"


class TaskStatus(StrEnum):
    IN_PROGRESS = "in_progress"
    DIAGNOSED = "diagnosed"
    UNRESOLVED = "unresolved"


class ProductionRule(StrEnum):
    OBSERVE = "PR-01"
    RETRIEVE = "PR-02"
    PROPOSE = "PR-03"
    RULE_BASED = "PR-04"
    REQUEST_TEST = "PR-05"
    EVALUATE = "PR-06"
    REVISE = "PR-07"
    TERMINATE = "PR-08"
    LEARN = "PR-09"


@dataclass(slots=True)
class WorkingMemory:
    """Agent-visible state for one independent diagnosis."""

    observation: NetworkObservation
    retrieval_cue: RetrievalCue
    remaining_budget: int
    goal: str = "diagnose the observed network problem"
    retrieval_status: RetrievalStatus | None = None
    retrieved_experience: ExperienceChunk | None = None
    active_hypothesis: FaultType | None = None
    rejected_hypotheses: set[FaultType] = field(default_factory=set)
    completed_tests: dict[DiagnosticAction, InspectionResult] = field(default_factory=dict)
    evidence: list[DiagnosticEvidence] = field(default_factory=list)
    modeled_time: float = 0.0
    task_status: TaskStatus = TaskStatus.IN_PROGRESS


@dataclass(frozen=True, slots=True)
class DiagnosticOutcome:
    status: TaskStatus
    diagnosis: FaultType | None


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """Evaluator-facing event stamped at the completion of a production."""

    rule: ProductionRule
    timestamp: float = 0.0
    remaining_budget: int = 0
    observation: NetworkObservation | None = None
    cue: RetrievalCue | None = None
    retrieval: RetrievalResult | None = None
    retrieval_requested_at: float | None = None
    candidate_activations: tuple[CandidateActivation, ...] = ()
    retrieval_suppressed: bool = False
    proposed_hypothesis: FaultType | None = None
    revised_hypothesis: FaultType | None = None
    requested_action: DiagnosticAction | None = None
    inspection_result: InspectionResult | None = None
    evidence: DiagnosticEvidence | None = None
    outcome: DiagnosticOutcome | None = None
    learned_chunk_id: str | None = None


@dataclass(frozen=True, slots=True)
class DiagnosticRun:
    """Completed run and its output trace, with no evaluator labels."""

    outcome: DiagnosticOutcome
    working_memory: WorkingMemory
    trace: tuple[TraceEvent, ...]
    mode: RunMode
    config: ACTRConfig


# This order only resolves choices within the observation's plausible set.
_RULE_ORDER = (
    FaultType.VLAN, FaultType.TRUNK, FaultType.GATEWAY,
    FaultType.ACL, FaultType.DHCP, FaultType.DNS,
)


class _RetrievalSession:
    """Own a frozen per-case snapshot and hide candidate details from control."""

    def __init__(self, memory: EpisodicMemory) -> None:
        self._memory = memory.clone()
        self._previous: tuple[RetrievalCue, frozenset[str]] | None = None

    def should_request(self, cue: RetrievalCue, rejected: set[FaultType]) -> bool:
        eligible = frozenset(
            chunk.chunk_id
            for chunk in self._memory.chunks
            if chunk.reference_history and cue.matches(chunk) and chunk.fault_type not in rejected
        )
        signature = (cue, eligible)
        if signature == self._previous:
            return False
        self._previous = signature
        return True

    def request(
        self, state: WorkingMemory, config: ACTRConfig, record: Callable[[TraceEvent], None]
    ) -> RetrievalResult:
        requested_at = state.modeled_time
        result, diagnostics = retrieve_with_diagnostics(
            state.retrieval_cue,
            requested_at,
            self._memory,
            config,
            rejected_hypotheses=state.rejected_hypotheses,
        )
        record(TraceEvent(
            ProductionRule.RETRIEVE,
            timestamp=requested_at + result.latency,
            remaining_budget=state.remaining_budget,
            retrieval=result,
            retrieval_requested_at=requested_at,
            candidate_activations=diagnostics,
        ))
        return result


class _Diagnosis:
    def __init__(
        self, network: NetworkView, budget: int, config: ACTRConfig
    ) -> None:
        if type(budget) is not int or budget < 0:
            raise ValueError("diagnostic budget must be a non-negative integer")
        self.network = network
        self.config = config
        self.state = WorkingMemory(network.observation, network.observation.retrieval_cue(), budget)
        self.trace: list[TraceEvent] = []
        self._production_count = 0
        self._retrieval_time = 0.0

    def _charge_production(self) -> None:
        self._production_count += 1
        self.state.modeled_time = (
            self._production_count * self.config.production_time + self._retrieval_time
        )

    def _record(self, event: TraceEvent) -> None:
        self.trace.append(replace(
            event, timestamp=self.state.modeled_time, remaining_budget=self.state.remaining_budget
        ))

    def _fire(self, event: TraceEvent) -> None:
        self._charge_production()
        self._record(event)

    def _propose(
        self, available: tuple[FaultType, ...], retrieval: _RetrievalSession | None
    ) -> FaultType:
        state = self.state
        suppressed = False
        if retrieval is not None:
            if retrieval.should_request(state.retrieval_cue, state.rejected_hypotheses):
                self._charge_production()
                result = retrieval.request(state, self.config, self.trace.append)
                self._retrieval_time += result.latency
                state.modeled_time += result.latency
                state.retrieval_status = result.status
                state.retrieved_experience = result.chunk
                if result.chunk is not None:
                    for hypothesis in available:
                        if hypothesis == result.chunk.fault_type:
                            state.active_hypothesis = hypothesis
                            self._fire(TraceEvent(ProductionRule.PROPOSE, proposed_hypothesis=hypothesis))
                            return hypothesis
            else:
                suppressed = True

        hypothesis = available[0]
        state.active_hypothesis = hypothesis
        self._fire(TraceEvent(
            ProductionRule.RULE_BASED, proposed_hypothesis=hypothesis, retrieval_suppressed=suppressed
        ))
        return hypothesis

    def run(self, mode: RunMode, retrieval: _RetrievalSession | None = None) -> DiagnosticRun:
        state = self.state
        self._fire(TraceEvent(ProductionRule.OBSERVE, observation=state.observation, cue=state.retrieval_cue))
        plausible = PLAUSIBLE_FAULTS[state.observation.symptom]
        diagnosis = None
        while state.remaining_budget > 0:
            available = tuple(
                fault for fault in _RULE_ORDER
                if fault in plausible
                and fault not in state.rejected_hypotheses
                and INSPECTION_FOR_FAULT[fault] not in state.completed_tests
            )
            if not available:
                break

            hypothesis = self._propose(available, retrieval)
            action = INSPECTION_FOR_FAULT[hypothesis]
            self._charge_production()
            state.remaining_budget -= 1
            result = self.network.inspect(action)
            state.completed_tests[action] = result
            self._record(TraceEvent(
                ProductionRule.REQUEST_TEST, requested_action=action, inspection_result=result
            ))

            evidence = interpret_evidence(hypothesis, result)
            state.evidence.append(evidence)
            self._fire(TraceEvent(ProductionRule.EVALUATE, evidence=evidence))
            if evidence.status is EvidenceStatus.CONFIRMS:
                diagnosis = hypothesis
                break

            if evidence.status is EvidenceStatus.RULES_OUT:
                state.rejected_hypotheses.add(hypothesis)
            state.active_hypothesis = None
            self._fire(TraceEvent(ProductionRule.REVISE, revised_hypothesis=hypothesis, evidence=evidence))

        state.task_status = TaskStatus.DIAGNOSED if diagnosis is not None else TaskStatus.UNRESOLVED
        outcome = DiagnosticOutcome(state.task_status, diagnosis)
        self._fire(TraceEvent(ProductionRule.TERMINATE, outcome=outcome))
        return DiagnosticRun(outcome, state, tuple(self.trace), mode, self.config)


def diagnose_actr(
    network: NetworkView,
    memory: EpisodicMemory,
    budget: int,
    config: ACTRConfig = ACTRConfig(),
    *,
    mode: RunMode = RunMode.EVALUATION,
) -> DiagnosticRun:
    """Diagnose using a private snapshot, with feedback handled separately."""
    return _Diagnosis(network, budget, config).run(mode, _RetrievalSession(memory))


def diagnose_baseline(
    network: NetworkView, budget: int, config: ACTRConfig = ACTRConfig()
) -> DiagnosticRun:
    """Diagnose with the fixed policy and shared productions."""
    return _Diagnosis(network, budget, config).run(RunMode.EVALUATION)


@dataclass(frozen=True, slots=True)
class PostTaskFeedback:
    """Caller-verified outcome. Timestamp uses the history's time coordinates."""

    episode_id: str
    timestamp: float
    fault_type: FaultType
    verified: bool


def learn_from_feedback(
    run: DiagnosticRun, memory: EpisodicMemory, feedback: PostTaskFeedback
) -> TraceEvent:
    """Fire PR-09 after a learning-mode task with explicitly verified feedback."""
    if run.mode is not RunMode.LEARNING or run.outcome.status is TaskStatus.IN_PROGRESS:
        raise ValueError("learning requires a completed learning-mode run")
    if feedback.verified is not True:
        raise ValueError("learning requires explicitly verified feedback")

    cue = run.working_memory.retrieval_cue
    chunk = memory.record_verified_episode(HistoricalEpisode(
        episode_id=feedback.episode_id,
        timestamp=feedback.timestamp,
        chunk_type=cue.chunk_type,
        symptom_pattern=cue.symptom_pattern,
        network_context=cue.network_context,
        fault_type=feedback.fault_type.value,
        diagnostic_action=INSPECTION_FOR_FAULT[feedback.fault_type].value,
    ))
    return TraceEvent(
        ProductionRule.LEARN,
        timestamp=run.working_memory.modeled_time + run.config.production_time,
        remaining_budget=run.working_memory.remaining_budget,
        learned_chunk_id=chunk.chunk_id,
    )
