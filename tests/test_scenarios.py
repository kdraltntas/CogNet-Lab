from dataclasses import fields, replace
from itertools import permutations

import pytest

from cognet.actr import retrieve
from cognet.memory import EpisodicMemory, ExperienceChunk, MemoryReference, RetrievalCue
from cognet.network import (
    INSPECTION_FOR_FAULT,
    PLAUSIBLE_FAULTS,
    DiagnosticAction,
    EvidenceStatus,
    FaultType,
    InspectionResult,
    Symptom,
    interpret_evidence,
)
from cognet.scenarios import EVALUATION_SCENARIOS


CASES = {case.scenario_id: case for case in EVALUATION_SCENARIOS}


def test_frozen_matrix_contains_six_distinct_and_six_ambiguous_cases():
    assert len(EVALUATION_SCENARIOS) == len(CASES) == 12
    distinct = [case for case in CASES.values() if len(PLAUSIBLE_FAULTS[case.observation.symptom]) == 1]
    ambiguous = [case for case in CASES.values() if len(PLAUSIBLE_FAULTS[case.observation.symptom]) == 2]
    assert len(distinct) == len(ambiguous) == 6
    assert {case.ground_truth for case in distinct} == set(FaultType)


@pytest.mark.parametrize(
    ("first", "second", "faults"),
    [
        ("A01", "A02", {FaultType.VLAN, FaultType.TRUNK}),
        ("A03", "A04", {FaultType.GATEWAY, FaultType.ACL}),
        ("A05", "A06", {FaultType.DHCP, FaultType.DNS}),
    ],
)
def test_ambiguous_pairs_share_observations_and_cues_but_not_ground_truth(first, second, faults):
    left, right = CASES[first], CASES[second]
    assert {left.ground_truth, right.ground_truth} == faults
    assert left.network_view().observation == right.network_view().observation
    assert left.observation.retrieval_cue() == right.observation.retrieval_cue()
    assert PLAUSIBLE_FAULTS[left.observation.symptom] == faults


def test_application_access_pair_exposes_no_ip_or_dns_inspection_initially():
    view = CASES["A05"].network_view()
    assert view.observation.symptom is Symptom.APPLICATION_ACCESS_FAILURE
    assert {field.name for field in fields(view.observation)} == {"symptom", "context"}
    assert view.observation.retrieval_cue().symptom_pattern == "application access failure"


@pytest.mark.parametrize("case", EVALUATION_SCENARIOS, ids=list(CASES))
def test_every_case_has_deterministic_results_and_only_one_confirmable_fault(case):
    view = case.network_view()
    for hypothesis, action in INSPECTION_FOR_FAULT.items():
        observed = view.inspect(action)
        assert observed == view.inspect(action) == case.network_view().inspect(action)
        assert observed.action is action
        assert all(key not in {"ground_truth", "scenario_id", "fault_type"} for key, _ in observed.facts)
        expected = EvidenceStatus.CONFIRMS if hypothesis == case.ground_truth else EvidenceStatus.RULES_OUT
        assert interpret_evidence(hypothesis, observed).status is expected


@pytest.mark.parametrize("case", EVALUATION_SCENARIOS, ids=list(CASES))
def test_confirming_evidence_is_available_in_at_most_two_tests_in_either_order(case):
    view = case.network_view()
    candidates = PLAUSIBLE_FAULTS[view.observation.symptom]
    assert case.ground_truth in candidates
    for order in permutations(candidates):
        for count, hypothesis in enumerate(order, start=1):
            evidence = interpret_evidence(hypothesis, view.inspect(INSPECTION_FOR_FAULT[hypothesis]))
            if evidence.status is EvidenceStatus.CONFIRMS:
                assert count <= 2 and hypothesis == case.ground_truth
                break
            assert evidence.status is EvidenceStatus.RULES_OUT
        else:
            pytest.fail("candidate inspections did not confirm any hypothesis")


@pytest.mark.parametrize(
    ("scenario", "action", "expected"),
    [
        ("D01", DiagnosticAction.INSPECT_VLAN, {"access_vlan": 30, "expected_vlan": 20}),
        ("D02", DiagnosticAction.INSPECT_TRUNK, {"allowed_vlans": (10,), "required_vlan": 20}),
        ("D03", DiagnosticAction.INSPECT_GATEWAY,
         {"configured_gateway": "192.0.2.254", "expected_gateway": "192.0.2.1"}),
        ("D04", DiagnosticAction.INSPECT_ACL, {"flow_verdict": "deny"}),
        ("D05", DiagnosticAction.INSPECT_DHCP, {"lease_probe": "no_offer"}),
        ("D06", DiagnosticAction.INSPECT_DNS, {"resolver_probe": "SERVFAIL"}),
    ],
)
def test_requested_inspection_returns_only_its_frozen_observable_facts(scenario, action, expected):
    assert dict(CASES[scenario].network_view().inspect(action).facts) == expected


def test_unrelated_or_incomplete_results_do_not_confirm_or_rule_out():
    view = CASES["A04"].network_view()
    acl_result = view.inspect(DiagnosticAction.INSPECT_ACL)
    assert interpret_evidence(FaultType.GATEWAY, acl_result).status is EvidenceStatus.INCONCLUSIVE
    incomplete = InspectionResult(DiagnosticAction.INSPECT_ACL, ())
    assert interpret_evidence(FaultType.ACL, incomplete).status is EvidenceStatus.INCONCLUSIVE


def test_view_and_inspection_do_not_consume_evaluator_metadata():
    case = CASES["A01"]
    view = case.network_view()
    relabeled = replace(case, scenario_id="private-marker", ground_truth=FaultType.DNS).network_view()
    assert {field.name for field in fields(view)} == {"observation", "inspect"}
    assert not hasattr(view.inspect, "__self__")
    assert view.observation == relabeled.observation
    for action in DiagnosticAction:
        assert view.inspect(action) == relabeled.inspect(action)


def test_action_catalog_covers_each_fault_once_and_unsupported_actions_are_rejected():
    assert set(INSPECTION_FOR_FAULT) == set(FaultType)
    assert set(INSPECTION_FOR_FAULT.values()) == set(DiagnosticAction)
    with pytest.raises(ValueError, match="unsupported diagnostic action"):
        CASES["D01"].network_view().inspect("diagnose everything")


def test_observation_cue_and_domain_identifiers_work_with_existing_memory_engine():
    cue = CASES["A03"].network_view().observation.retrieval_cue()
    assert cue == RetrievalCue("experience", "remote connectivity failure", "routed subnet")
    chunk = ExperienceChunk(
        chunk_id="historical-acl",
        chunk_type=cue.chunk_type,
        symptom_pattern=cue.symptom_pattern,
        network_context=cue.network_context,
        fault_type=FaultType.ACL.value,
        diagnostic_action=INSPECTION_FOR_FAULT[FaultType.ACL].value,
        reference_history=(MemoryReference(-1),),
    )
    memory = EpisodicMemory([chunk])
    for case_id in ("A03", "A04"):
        view = CASES[case_id].network_view()
        result = retrieve(view.observation.retrieval_cue(), 0, memory)
        assert result.chunk == chunk
        assert DiagnosticAction(result.chunk.diagnostic_action) is DiagnosticAction.INSPECT_ACL
