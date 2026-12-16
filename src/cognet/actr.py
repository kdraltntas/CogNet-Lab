"""Dynamic ACT-R activation and deterministic exact-match retrieval."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from math import exp, fsum, isfinite, log

from .config import ACTRConfig, _require_finite
from .memory import EpisodicMemory, ExperienceChunk, RetrievalCue


class RetrievalStatus(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"


class RetrievalFailure(StrEnum):
    NO_ELIGIBLE_CANDIDATE = "no_eligible_candidate"
    BELOW_THRESHOLD = "below_threshold"


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Agent-facing outcome. Chunk and activation are present on success."""

    status: RetrievalStatus
    chunk: ExperienceChunk | None
    activation: float | None
    latency: float
    failure_reason: RetrievalFailure | None = None


@dataclass(frozen=True, slots=True)
class CandidateActivation:
    """Evaluator-facing score of one eligible chunk."""

    chunk_id: str
    activation: float


def base_level_activation(chunk: ExperienceChunk, current_time: float, config: ACTRConfig) -> float:
    """Compute activation from the chunk's current reference ages in seconds."""
    _require_finite("current simulated time", current_time)
    if not chunk.reference_history:
        raise ValueError("activation requires at least one reference")

    log_ages: list[float] = []
    for reference in chunk.reference_history:
        age = current_time - reference.timestamp
        _require_finite("reference age", age)
        if age <= 0:
            raise ValueError("reference age must be strictly positive")
        log_ages.append(log(age))

    # Factor out the youngest reference before exponentiating to avoid overflow
    # or underflow in individual age powers.
    youngest = min(log_ages)
    relative_strength = fsum(exp(-config.decay * (log_age - youngest)) for log_age in log_ages)
    activation = log(relative_strength) - config.decay * youngest + config.activation_offset
    _require_finite("base-level activation", activation)
    return activation


def successful_retrieval_latency(activation: float, config: ACTRConfig) -> float:
    """Return F × exp(-f × activation) in simulated seconds."""
    _require_finite("activation", activation)
    try:
        latency = exp(log(config.latency_factor) - config.latency_exponent * activation)
    except OverflowError as error:
        raise ValueError("retrieval latency is outside the positive finite float range") from error
    if not isfinite(latency) or latency <= 0:
        raise ValueError("retrieval latency is outside the positive finite float range")
    return latency


def failure_latency(config: ACTRConfig) -> float:
    """Return the latency of a failed request using the retrieval threshold."""
    return successful_retrieval_latency(config.retrieval_threshold, config)


def retrieve(
    cue: RetrievalCue,
    current_time: float,
    memory: EpisodicMemory,
    config: ACTRConfig = ACTRConfig(),
    *,
    rejected_hypotheses: Iterable[str] = (),
) -> RetrievalResult:
    """Return the retrieved experience or a modeled failure without changing memory."""
    result, _ = retrieve_with_diagnostics(
        cue, current_time, memory, config, rejected_hypotheses=rejected_hypotheses
    )
    return result


def retrieve_with_diagnostics(
    cue: RetrievalCue,
    current_time: float,
    memory: EpisodicMemory,
    config: ACTRConfig = ACTRConfig(),
    *,
    rejected_hypotheses: Iterable[str] = (),
) -> tuple[RetrievalResult, tuple[CandidateActivation, ...]]:
    """Also return ranked candidate scores for an evaluator or trace recorder."""
    _require_finite("current simulated time", current_time)
    rejected = frozenset(rejected_hypotheses)
    scores = [
        (chunk, base_level_activation(chunk, current_time, config))
        for chunk in memory.chunks
        if cue.matches(chunk) and chunk.fault_type not in rejected and chunk.reference_history
    ]
    scores.sort(key=lambda item: (-item[1], item[0].chunk_id))
    diagnostics = tuple(CandidateActivation(chunk.chunk_id, score) for chunk, score in scores)

    if scores:
        chunk, activation = scores[0]
        if activation >= config.retrieval_threshold:
            return RetrievalResult(
                RetrievalStatus.SUCCESS,
                chunk,
                activation,
                successful_retrieval_latency(activation, config),
            ), diagnostics

    reason = (
        RetrievalFailure.BELOW_THRESHOLD if scores else RetrievalFailure.NO_ELIGIBLE_CANDIDATE
    )
    return RetrievalResult(
        RetrievalStatus.FAILURE, None, None, failure_latency(config), reason
    ), diagnostics
