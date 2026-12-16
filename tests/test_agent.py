from dataclasses import replace
from math import exp

import pytest

from cognet.actr import RetrievalFailure, RetrievalStatus
from cognet.agent import (
    PostTaskFeedback,
    ProductionRule,
    RunMode,
    TaskStatus,
    diagnose_actr,
    diagnose_baseline,
    learn_from_feedback,
)
from cognet.config import ACTRConfig
from cognet.memory import EpisodicMemory, ExperienceChunk, MemoryReference
from cognet.network import (
    INSPECTION_FOR_FAULT,
    DiagnosticAction,
    EvidenceStatus,
    FaultType,
    InspectionResult,
    NetworkView,
)
from cognet.scenarios import EVALUATION_SCENARIOS


CASES = {case.scenario_id: case for case in EVALUATION_SCENARIOS}


def make_history(view, histories, *, request_time=0.1):
    cue = view.observation.retrieval_cue()
    return EpisodicMemory(
        ExperienceChunk(
            chunk_id=f"historical-{fault.value}",
            chunk_type=cue.chunk_type,
            symptom_pattern=cue.symptom_pattern,
            network_context=cue.network_context,
            fault_type=fault.value,
            diagnostic_action=INSPECTION_FOR_FAULT[fault].value,
            reference_history=tuple(MemoryReference(request_time - age) for age in ages),
        )
        for fault, ages in histories.items()
    )


def rules(run):
    return [event.rule.value for event in run.trace]


def requests(run):
    return [event for event in run.trace if event.rule is ProductionRule.RETRIEVE]


def test_acl_worked_example_reproduces_both_complete_decision_cycles():
    view = CASES["A04"].network_view()
    gateway_ages, acl_ages = (100, 110, 120), (10, 20, 30)
    memory = make_history(view, {FaultType.GATEWAY: gateway_ages, FaultType.ACL: acl_ages})
    result = diagnose_actr(view, memory, 2)
    baseline = diagnose_baseline(view, 2)

    assert result.outcome == baseline.outcome
    assert result.outcome.diagnosis is FaultType.ACL
    assert rules(result) == ["PR-01", "PR-02", "PR-03", "PR-05", "PR-06", "PR-08"]
    assert rules(baseline) == [
        "PR-01", "PR-04", "PR-05", "PR-06", "PR-07", "PR-04", "PR-05", "PR-06", "PR-08"
    ]
    assert list(result.working_memory.completed_tests) == [DiagnosticAction.INSPECT_ACL]
    assert list(baseline.working_memory.completed_tests) == [
        DiagnosticAction.INSPECT_GATEWAY, DiagnosticAction.INSPECT_ACL,
    ]
    event, = requests(result)
    latency = 0.2 / sum(age**-0.5 for age in acl_ages)
    assert event.retrieval_requested_at == pytest.approx(0.1)
    assert event.retrieval.latency == pytest.approx(latency)
    assert event.timestamp == pytest.approx(0.1 + latency)
    assert result.working_memory.modeled_time == pytest.approx(0.30 + latency)
    assert result.working_memory.modeled_time == pytest.approx(0.576852, abs=0.0000005)
    assert baseline.working_memory.modeled_time == pytest.approx(0.450)


def test_misleading_retrieval_is_revised_and_rejected_chunk_is_excluded():
    view = CASES["A04"].network_view()
    memory = make_history(view, {FaultType.GATEWAY: (1,), FaultType.ACL: (10,)})
    run = diagnose_actr(view, memory, 2)

    assert run.working_memory.rejected_hypotheses == {FaultType.GATEWAY}
    assert [event.proposed_hypothesis for event in run.trace if event.proposed_hypothesis] == [
        FaultType.GATEWAY, FaultType.ACL,
    ]
    revision, = [event for event in run.trace if event.rule is ProductionRule.REVISE]
    assert revision.revised_hypothesis is FaultType.GATEWAY
    assert revision.evidence.status is EvidenceStatus.RULES_OUT
    first, second = requests(run)
    assert [item.chunk_id for item in first.candidate_activations] == [
        "historical-gateway", "historical-acl",
    ]
    assert [item.chunk_id for item in second.candidate_activations] == ["historical-acl"]
    assert second.retrieval_requested_at == pytest.approx(7 * 0.05 + first.retrieval.latency)
    assert run.outcome.diagnosis is FaultType.ACL


@pytest.mark.parametrize(
    ("case_id", "first", "second"),
    [
        ("A02", FaultType.VLAN, FaultType.TRUNK),
        ("A04", FaultType.GATEWAY, FaultType.ACL),
        ("A06", FaultType.DHCP, FaultType.DNS),
    ],
)
def test_empty_memory_fails_then_shares_fixed_order_and_suppresses_unchanged_retry(case_id, first, second):
    view = CASES[case_id].network_view()
    baseline = diagnose_baseline(view, 2)
    actr = diagnose_actr(view, EpisodicMemory(), 2)
    assert list(actr.working_memory.completed_tests) == list(baseline.working_memory.completed_tests)
    assert list(baseline.working_memory.completed_tests) == [
        INSPECTION_FOR_FAULT[first], INSPECTION_FOR_FAULT[second],
    ]
    assert actr.outcome == baseline.outcome
    event, = requests(actr)
    assert event.retrieval.status is RetrievalStatus.FAILURE
    assert event.retrieval.failure_reason is RetrievalFailure.NO_ELIGIBLE_CANDIDATE
    assert event.retrieval.latency == pytest.approx(0.2 * exp(2.0))
    assert actr.working_memory.modeled_time == pytest.approx(
        baseline.working_memory.modeled_time + 0.05 + event.retrieval.latency
    )
    fallback = [event for event in actr.trace if event.rule is ProductionRule.RULE_BASED]
    assert [event.retrieval_suppressed for event in fallback] == [False, True]


def test_below_threshold_retrieval_uses_fallback_without_exposing_its_score_to_control():
    view = CASES["A04"].network_view()
    memory = make_history(view, {FaultType.ACL: (100,)})
    run = diagnose_actr(view, memory, 1)
    event, = requests(run)
    assert event.retrieval.failure_reason is RetrievalFailure.BELOW_THRESHOLD
    assert event.retrieval.activation is None
    assert [item.chunk_id for item in event.candidate_activations] == ["historical-acl"]
    assert list(run.working_memory.completed_tests) == [DiagnosticAction.INSPECT_GATEWAY]
    assert run.outcome.status is TaskStatus.UNRESOLVED


def test_successful_retrieval_of_implausible_hypothesis_falls_back():
    view = CASES["D03"].network_view()
    memory = make_history(view, {FaultType.DNS: (1,)})
    run = diagnose_actr(view, memory, 1)
    assert requests(run)[0].retrieval.status is RetrievalStatus.SUCCESS
    assert ProductionRule.PROPOSE.value not in rules(run)
    assert run.outcome.diagnosis is FaultType.GATEWAY


def test_inconclusive_result_is_not_rejection_or_confirmation_and_is_not_retested():
    view = CASES["A04"].network_view()

    def inspect(action):
        if action is DiagnosticAction.INSPECT_GATEWAY:
            return InspectionResult(action, ())
        return view.inspect(action)

    network = NetworkView(view.observation, inspect)
    memory = make_history(network, {FaultType.GATEWAY: (1,), FaultType.ACL: (10,)})
    run = diagnose_actr(network, memory, 3)
    first, second = run.working_memory.evidence
    assert first.status is EvidenceStatus.INCONCLUSIVE
    assert second.status is EvidenceStatus.CONFIRMS
    assert run.working_memory.rejected_hypotheses == set()
    assert list(run.working_memory.completed_tests) == [
        DiagnosticAction.INSPECT_GATEWAY, DiagnosticAction.INSPECT_ACL,
    ]
    assert len(requests(run)) == 1
    assert any(event.retrieval_suppressed for event in run.trace)
    assert run.outcome.diagnosis is FaultType.ACL


def test_last_available_test_is_interpreted_before_termination():
    view = CASES["A04"].network_view()
    restricted = diagnose_baseline(view, 1)
    sufficient = diagnose_baseline(view, 2)
    assert restricted.outcome.status is TaskStatus.UNRESOLVED
    assert restricted.outcome.diagnosis is None
    assert restricted.working_memory.evidence[-1].status is EvidenceStatus.RULES_OUT
    assert sufficient.outcome.diagnosis is FaultType.ACL
    assert sufficient.trace[-2].evidence.status is EvidenceStatus.CONFIRMS
    assert sufficient.trace[-1].outcome == sufficient.outcome
    assert restricted.working_memory.remaining_budget == sufficient.working_memory.remaining_budget == 0


def test_no_positive_evidence_terminates_without_retests_despite_remaining_budget():
    view = CASES["A04"].network_view()
    actions = []

    def inspect(action):
        actions.append(action)
        return InspectionResult(action, ())

    run = diagnose_baseline(NetworkView(view.observation, inspect), 10)
    assert run.outcome.status is TaskStatus.UNRESOLVED
    assert run.outcome.diagnosis is None
    assert run.working_memory.remaining_budget == 8
    assert actions == [DiagnosticAction.INSPECT_GATEWAY, DiagnosticAction.INSPECT_ACL]
    assert all(item.status is EvidenceStatus.INCONCLUSIVE for item in run.working_memory.evidence)


def test_zero_budget_never_requests_a_test_or_retrieval():
    view = CASES["A04"].network_view()
    run = diagnose_actr(view, EpisodicMemory(), 0)
    assert rules(run) == ["PR-01", "PR-08"]
    assert run.outcome.status is TaskStatus.UNRESOLVED
    assert run.working_memory.completed_tests == {}


@pytest.mark.parametrize("budget", [-1, 1.5, True])
def test_invalid_diagnostic_budget_is_rejected(budget):
    with pytest.raises(ValueError, match="diagnostic budget"):
        diagnose_baseline(CASES["A04"].network_view(), budget)


def test_baseline_never_opens_episodic_memory_or_retrieves(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("the fixed baseline accessed episodic memory")

    monkeypatch.setattr(EpisodicMemory, "clone", forbidden)
    monkeypatch.setattr("cognet.agent.retrieve_with_diagnostics", forbidden)
    run = diagnose_baseline(CASES["D06"].network_view(), 1)
    assert run.outcome.diagnosis is FaultType.DNS
    assert run.working_memory.retrieval_status is None
    assert all(event.retrieval is None and not event.candidate_activations for event in run.trace)


def test_production_timing_uses_configured_cost_and_inspection_takes_zero_modeled_time():
    config = ACTRConfig(production_time=0.125)
    view = CASES["A04"].network_view()
    memory = make_history(view, {FaultType.ACL: (1,)}, request_time=0.25)
    run = diagnose_actr(view, memory, 1, config)
    assert [event.timestamp for event in run.trace] == pytest.approx(
        [0.125, 0.45, 0.575, 0.7, 0.825, 0.95]
    )
    assert run.trace[3].requested_action is DiagnosticAction.INSPECT_ACL
    assert run.trace[3].inspection_result == view.inspect(DiagnosticAction.INSPECT_ACL)


def test_evaluation_resets_working_state_and_returns_identical_trace_after_another_case():
    view = CASES["A04"].network_view()
    memory = make_history(view, {FaultType.ACL: (10,)})
    before = memory.chunks
    first = diagnose_actr(view, memory, 2)
    diagnose_actr(CASES["A03"].network_view(), memory, 2)
    repeated = diagnose_actr(view, memory, 2)

    assert repeated.trace == first.trace
    assert repeated.working_memory == first.working_memory
    assert repeated.working_memory is not first.working_memory
    assert memory.chunks == before
    assert memory.episodes == ()


def test_trace_has_observation_proposal_result_evidence_budget_and_outcome():
    view = CASES["A04"].network_view()
    run = diagnose_baseline(view, 2)
    observe, propose, test, evaluate, revise, next_proposal, last_test, confirm, end = run.trace
    assert observe.observation == view.observation
    assert observe.cue == view.observation.retrieval_cue()
    assert propose.proposed_hypothesis is revise.revised_hypothesis is FaultType.GATEWAY
    assert next_proposal.proposed_hypothesis is FaultType.ACL
    assert test.inspection_result == view.inspect(test.requested_action)
    assert last_test.inspection_result == view.inspect(last_test.requested_action)
    assert evaluate.evidence.status is EvidenceStatus.RULES_OUT
    assert confirm.evidence.status is EvidenceStatus.CONFIRMS
    assert [event.remaining_budget for event in run.trace] == [2, 2, 1, 1, 1, 1, 0, 0, 0]
    assert end.outcome == run.outcome


def test_diagnosis_cannot_depend_on_case_id_or_evaluator_label():
    case = CASES["A04"]
    view = case.network_view()
    different_metadata = replace(case, scenario_id="hidden-marker", ground_truth=FaultType.DHCP)
    memory = make_history(view, {FaultType.ACL: (10,)})
    original = diagnose_actr(view, memory, 1)
    relabeled = diagnose_actr(different_metadata.network_view(), memory, 1)
    assert original.trace == relabeled.trace
    assert original.outcome == relabeled.outcome
    assert "hidden-marker" not in repr(relabeled)


def test_learning_requires_learning_mode_and_verified_post_task_feedback():
    view = CASES["A04"].network_view()
    memory = EpisodicMemory()
    feedback = PostTaskFeedback("training-1", 100.0, FaultType.ACL, verified=True)
    evaluation = diagnose_actr(view, memory, 1)
    learner = diagnose_actr(view, memory, 1, mode=RunMode.LEARNING)
    assert evaluation.outcome == learner.outcome
    assert rules(learner)[-1] == "PR-08"
    with pytest.raises(ValueError, match="learning-mode"):
        learn_from_feedback(evaluation, memory, feedback)
    with pytest.raises(ValueError, match="explicitly verified"):
        learn_from_feedback(learner, memory, replace(feedback, verified=False))
    assert memory.chunks == ()

    event = learn_from_feedback(learner, memory, feedback)
    assert event.rule is ProductionRule.LEARN
    assert event.timestamp == pytest.approx(learner.working_memory.modeled_time + 0.05)
    chunk, = memory.chunks
    assert chunk.chunk_id == event.learned_chunk_id
    assert chunk.fault_type == "acl"
    assert chunk.reference_history == (MemoryReference(100.0, "training-1"),)
    assert learn_from_feedback(learner, memory, feedback) == event
    assert memory.chunks == (chunk,)
