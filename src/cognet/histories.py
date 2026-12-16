"""Predeclared synthetic episodes, keyed only by the visible symptom."""

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from .config import ACTRConfig
from .memory import EpisodicMemory, HistoricalEpisode
from .network import INSPECTION_FOR_FAULT, FaultType, NetworkObservation, Symptom


class Condition(StrEnum):
    BASELINE = "M0"
    NOVICE = "M1"
    INTERMEDIATE = "M2"
    EXPERIENCED = "M3"
    LOW_FREQUENCY_OLD = "C1"
    LOW_FREQUENCY_RECENT = "C2"
    HIGH_FREQUENCY_OLD = "C3"
    HIGH_FREQUENCY_RECENT = "C4"


class AmbiguityPair(StrEnum):
    VLAN_TRUNK = "vlan_trunk"
    GATEWAY_ACL = "gateway_acl"
    DHCP_DNS = "dhcp_dns"


@dataclass(frozen=True, slots=True)
class CueAssignment:
    primary: FaultType
    alternative: FaultType | None = None
    pair: AmbiguityPair | None = None


CUE_ASSIGNMENTS = MappingProxyType({
    Symptom.SAME_SWITCH_UNREACHABLE: CueAssignment(FaultType.VLAN),
    Symptom.CROSS_SWITCH_UNREACHABLE: CueAssignment(FaultType.TRUNK),
    Symptom.OFF_SUBNET_UNREACHABLE: CueAssignment(FaultType.GATEWAY),
    Symptom.SINGLE_SERVICE_BLOCKED: CueAssignment(FaultType.ACL),
    Symptom.ADDRESS_SETUP_STALLED: CueAssignment(FaultType.DHCP),
    Symptom.NAME_ACCESS_FAILURE: CueAssignment(FaultType.DNS),
    Symptom.LOCAL_SERVICE_UNREACHABLE: CueAssignment(
        FaultType.VLAN, FaultType.TRUNK, AmbiguityPair.VLAN_TRUNK
    ),
    Symptom.REMOTE_CONNECTIVITY_FAILURE: CueAssignment(
        FaultType.ACL, FaultType.GATEWAY, AmbiguityPair.GATEWAY_ACL
    ),
    Symptom.APPLICATION_ACCESS_FAILURE: CueAssignment(
        FaultType.DHCP, FaultType.DNS, AmbiguityPair.DHCP_DNS
    ),
})


@dataclass(frozen=True, slots=True)
class ReferenceAges:
    primary: tuple[int, ...]
    alternative: tuple[int, ...]


PROFILE_AGES = MappingProxyType({
    Condition.NOVICE: ReferenceAges((100,), (100,)),
    Condition.INTERMEDIATE: ReferenceAges((20, 30), (100,)),
    Condition.EXPERIENCED: ReferenceAges((10, 20, 30), (30, 40)),
})
FACTORIAL_AGES = MappingProxyType({
    Condition.LOW_FREQUENCY_OLD: ReferenceAges((100,), (25,)),
    Condition.LOW_FREQUENCY_RECENT: ReferenceAges((10,), (25,)),
    Condition.HIGH_FREQUENCY_OLD: ReferenceAges((100, 110, 120), (25,)),
    Condition.HIGH_FREQUENCY_RECENT: ReferenceAges((10, 20, 30), (25,)),
})


def build_history(
    observation: NetworkObservation, condition: Condition, config: ACTRConfig
) -> EpisodicMemory:
    """Build a fresh history without case IDs, labels, or inspection results."""
    if condition is Condition.BASELINE:
        raise ValueError("the rule-based baseline has no episodic history")

    assignment = CUE_ASSIGNMENTS[observation.symptom]
    if condition in FACTORIAL_AGES:
        if assignment.alternative is None:
            raise ValueError("factorial histories require an ambiguous cue")
        ages = FACTORIAL_AGES[condition]
    else:
        ages = PROFILE_AGES[condition]

    histories = {assignment.primary: ages.primary}
    if assignment.alternative is not None:
        histories[assignment.alternative] = ages.alternative

    cue = observation.retrieval_cue()
    first_request = 2 * config.production_time
    memory = EpisodicMemory()
    # Allocate stable chunk IDs in symbolic fault order for every condition.
    for fault in sorted(histories):
        for index, age in enumerate(histories[fault], start=1):
            memory.record_verified_episode(HistoricalEpisode(
                episode_id=f"hist-{condition.value}-{observation.symptom.name.lower()}-{fault.value}-{index:02d}",
                timestamp=first_request - age,
                chunk_type=cue.chunk_type,
                symptom_pattern=cue.symptom_pattern,
                network_context=cue.network_context,
                fault_type=fault.value,
                diagnostic_action=INSPECTION_FOR_FAULT[fault].value,
            ))
    return memory
