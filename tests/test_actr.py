from dataclasses import fields, replace
from math import exp, log

import pytest

from cognet.actr import (
    CandidateActivation,
    RetrievalFailure,
    RetrievalStatus,
    base_level_activation,
    failure_latency,
    retrieve,
    retrieve_with_diagnostics,
    successful_retrieval_latency,
)
from cognet.config import ACTRConfig
from cognet.memory import EpisodicMemory, ExperienceChunk, MemoryReference, RetrievalCue


CONFIG = ACTRConfig()
CUE = RetrievalCue("experience", "remote connectivity failure", "routed subnet")


def make_chunk(chunk_id: str, fault_type: str, *ages: float) -> ExperienceChunk:
    """Create a chunk whose given reference ages apply at modeled time zero."""
    return ExperienceChunk(
        chunk_id=chunk_id,
        chunk_type=CUE.chunk_type,
        symptom_pattern=CUE.symptom_pattern,
        network_context=CUE.network_context,
        fault_type=fault_type,
        diagnostic_action=f"inspect {fault_type}",
        reference_history=tuple(MemoryReference(-age) for age in ages),
    )


def test_approved_configuration_defaults():
    assert CONFIG == ACTRConfig(0.5, 0.0, 1.0, -2.0, 0.2, 0.05)


@pytest.mark.parametrize("field", [field.name for field in fields(ACTRConfig)])
def test_all_configuration_parameters_must_be_finite(field):
    with pytest.raises(ValueError, match=field):
        ACTRConfig(**{field: float("nan")})


@pytest.mark.parametrize("field", ["decay", "latency_exponent", "latency_factor", "production_time"])
@pytest.mark.parametrize("value", [0, -1])
def test_positive_configuration_domains(field, value):
    with pytest.raises(ValueError, match=field):
        ACTRConfig(**{field: value})


def test_more_references_increase_activation_at_fixed_time():
    single = make_chunk("a", "gateway", 100)
    repeated = make_chunk("a", "gateway", 100, 110, 120)
    assert base_level_activation(repeated, 0, CONFIG) > base_level_activation(single, 0, CONFIG)


def test_younger_references_increase_activation_at_equal_frequency():
    older = make_chunk("a", "gateway", 100, 110, 120)
    recent = make_chunk("a", "gateway", 10, 20, 30)
    assert base_level_activation(recent, 0, CONFIG) > base_level_activation(older, 0, CONFIG)


def test_activation_decays_as_simulated_time_advances():
    chunk = make_chunk("a", "gateway", 10, 20)
    activation_now = base_level_activation(chunk, 0, CONFIG)
    activation_later = base_level_activation(chunk, 30, CONFIG)
    assert activation_later == pytest.approx(log(40**-0.5 + 50**-0.5))
    assert activation_later < activation_now


@pytest.mark.parametrize("age", [1e-200, 1e200])
def test_log_domain_keeps_activation_finite_for_extreme_valid_ages(age):
    config = replace(CONFIG, decay=10)
    chunk = make_chunk("a", "gateway", age)
    assert base_level_activation(chunk, 0, config) == pytest.approx(-10 * log(age))


def test_age_is_calculated_before_conversion_to_float():
    timestamp = 2**53
    chunk = replace(make_chunk("a", "gateway"), reference_history=(MemoryReference(timestamp),))
    assert base_level_activation(chunk, timestamp + 1, CONFIG) == 0


def test_successful_latency_decreases_with_activation():
    assert successful_retrieval_latency(1.0, CONFIG) < successful_retrieval_latency(-1.0, CONFIG)
    assert successful_retrieval_latency(1.0, CONFIG) == pytest.approx(0.2 * exp(-1.0))


def test_configurable_parameters_follow_generalized_equations():
    config = replace(CONFIG, decay=0.7, activation_offset=0.25, latency_exponent=1.2)
    chunk = make_chunk("a", "gateway", 10, 20)
    expected = log(10**-0.7 + 20**-0.7) + 0.25
    actual = retrieve(CUE, 0, EpisodicMemory([chunk]), config)
    assert actual.activation == pytest.approx(expected)
    assert actual.latency == pytest.approx(0.2 * exp(-1.2 * expected))
    assert failure_latency(config) == pytest.approx(0.2 * exp(2.4))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("chunk_type", "other"),
        ("symptom_pattern", "Remote connectivity failure"),
        ("network_context", "switched segment"),
    ],
)
def test_each_cue_field_matches_exactly(field, value):
    eligible = make_chunk("a", "gateway", 10)
    mismatched = replace(make_chunk("b", "acl", 1), **{field: value})
    result, diagnostics = retrieve_with_diagnostics(CUE, 0, EpisodicMemory([mismatched, eligible]))
    assert result.chunk == eligible
    assert [candidate.chunk_id for candidate in diagnostics] == ["a"]


def test_threshold_equality_succeeds():
    # Age 1 yields ln(1) == 0 exactly.
    chunk = make_chunk("a", "gateway", 1)
    config = replace(CONFIG, retrieval_threshold=0)
    result = retrieve(CUE, 0, EpisodicMemory([chunk]), config)
    assert result.status is RetrievalStatus.SUCCESS
    assert result.activation == config.retrieval_threshold
    assert result.chunk == chunk
    assert result.latency == pytest.approx(0.2)
    assert result.failure_reason is None


def test_below_threshold_failure_keeps_candidate_score_with_evaluator():
    chunk = make_chunk("a", "gateway", 100)
    result, diagnostics = retrieve_with_diagnostics(CUE, 0, EpisodicMemory([chunk]))
    assert result.status is RetrievalStatus.FAILURE
    assert result.failure_reason is RetrievalFailure.BELOW_THRESHOLD
    assert result.chunk is None
    assert result.activation is None
    assert result.latency == pytest.approx(0.2 * exp(2))
    assert len(diagnostics) == 1
    assert diagnostics[0].chunk_id == "a"
    assert diagnostics[0].activation == pytest.approx(log(0.1))


@pytest.mark.parametrize("chunks", [(), (make_chunk("empty", "gateway"),)])
def test_no_eligible_candidate_in_empty_or_zero_reference_memory(chunks):
    result, diagnostics = retrieve_with_diagnostics(CUE, 0, EpisodicMemory(chunks))
    assert result.status is RetrievalStatus.FAILURE
    assert result.failure_reason is RetrievalFailure.NO_ELIGIBLE_CANDIDATE
    assert result.chunk is None
    assert result.activation is None
    assert result.latency == pytest.approx(0.2 * exp(2))
    assert diagnostics == ()


@pytest.mark.parametrize("timestamp", [0, 1])
def test_zero_and_negative_reference_ages_are_rejected(timestamp):
    chunk = replace(make_chunk("a", "gateway"), reference_history=(MemoryReference(timestamp),))
    with pytest.raises(ValueError, match="strictly positive"):
        retrieve(CUE, 0, EpisodicMemory([chunk]))


def test_nonfinite_age_from_finite_timestamps_is_rejected():
    chunk = make_chunk("a", "gateway", 1e308)
    with pytest.raises(ValueError, match="reference age must be a finite number"):
        retrieve(CUE, 1e308, EpisodicMemory([chunk]))


@pytest.mark.parametrize("invalid_time", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_request_time_is_rejected_even_for_empty_memory(invalid_time):
    with pytest.raises(ValueError, match="current simulated time"):
        retrieve(CUE, invalid_time, EpisodicMemory())


def test_rejected_hypothesis_is_ineligible_even_with_higher_activation():
    gateway = make_chunk("a", "gateway", 1)
    acl = make_chunk("b", "acl", 10)
    result, diagnostics = retrieve_with_diagnostics(
        CUE, 0, EpisodicMemory([gateway, acl]), rejected_hypotheses={"gateway"}
    )
    assert result.chunk == acl
    assert [candidate.chunk_id for candidate in diagnostics] == ["b"]


@pytest.mark.parametrize("reverse", [False, True])
def test_ties_use_ascending_chunk_id_independently_of_insertion_order(reverse):
    first = make_chunk("a", "gateway", 10)
    second = make_chunk("z", "acl", 10)
    chunks = [first, second]
    if reverse:
        chunks.reverse()
    result, diagnostics = retrieve_with_diagnostics(CUE, 0, EpisodicMemory(chunks))
    assert result.chunk == first
    assert diagnostics == (
        CandidateActivation("a", result.activation),
        CandidateActivation("z", result.activation),
    )


def test_retrieval_recomputes_scores_without_mutating_memory():
    chunk = make_chunk("a", "gateway", 10, 20)
    memory = EpisodicMemory([chunk])
    before = memory.clone()
    initial = retrieve(CUE, 0, memory)
    later = retrieve(CUE, 10, memory)
    assert initial.activation > later.activation
    assert initial.latency < later.latency
    assert memory.chunks == before.chunks
    assert memory.episodes == before.episodes


def test_worked_example_selects_most_activated_acl_chunk():
    gateway_ages = (100, 110, 120)
    acl_ages = (10, 20, 30)
    gateway = make_chunk("a", "gateway", *gateway_ages)
    acl = make_chunk("z", "acl", *acl_ages)
    expected_gateway = log(sum(age**-0.5 for age in gateway_ages))
    expected_acl = log(sum(age**-0.5 for age in acl_ages))
    expected_latency = 0.2 * exp(-expected_acl)

    result, diagnostics = retrieve_with_diagnostics(CUE, 0, EpisodicMemory([gateway, acl]))

    assert result.status is RetrievalStatus.SUCCESS
    assert result.chunk == acl
    assert result.activation == pytest.approx(expected_acl)
    assert result.latency == pytest.approx(expected_latency)
    assert result.latency == pytest.approx(0.277, abs=0.0005)
    assert diagnostics[0].chunk_id == acl.chunk_id
    assert diagnostics[0].activation == pytest.approx(expected_acl)
    assert diagnostics[1].chunk_id == gateway.chunk_id
    assert diagnostics[1].activation == pytest.approx(expected_gateway)
