"""Observable synthetic network inputs and shared diagnostic knowledge."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from .memory import RetrievalCue


class FaultType(StrEnum):
    VLAN = "vlan"
    TRUNK = "trunk"
    GATEWAY = "gateway"
    ACL = "acl"
    DHCP = "dhcp"
    DNS = "dns"


class DiagnosticAction(StrEnum):
    INSPECT_VLAN = "inspect vlan"
    INSPECT_TRUNK = "inspect trunk"
    INSPECT_GATEWAY = "inspect gateway"
    INSPECT_ACL = "inspect acl"
    INSPECT_DHCP = "inspect dhcp"
    INSPECT_DNS = "inspect dns"


class NetworkContext(StrEnum):
    SWITCHED_SEGMENT = "switched segment"
    ROUTED_SUBNET = "routed subnet"
    CLIENT_ACCESS = "client access"


class Symptom(StrEnum):
    SAME_SWITCH_UNREACHABLE = "same-switch peer unreachable"
    CROSS_SWITCH_UNREACHABLE = "cross-switch peer unreachable"
    OFF_SUBNET_UNREACHABLE = "off-subnet destinations unreachable"
    SINGLE_SERVICE_BLOCKED = "single remote service unreachable"
    ADDRESS_SETUP_STALLED = "automatic address setup stalled"
    NAME_ACCESS_FAILURE = "named endpoint unavailable while numeric endpoint works"
    LOCAL_SERVICE_UNREACHABLE = "local service unreachable"
    REMOTE_CONNECTIVITY_FAILURE = "remote connectivity failure"
    APPLICATION_ACCESS_FAILURE = "application access failure"


@dataclass(frozen=True, slots=True)
class NetworkObservation:
    """Initial symptom and observable network setting."""

    symptom: Symptom
    context: NetworkContext

    def retrieval_cue(self) -> RetrievalCue:
        return RetrievalCue("experience", self.symptom.value, self.context.value)


type FactValue = int | str | tuple[int, ...]


@dataclass(frozen=True, slots=True)
class InspectionResult:
    """Facts returned by exactly one requested inspection."""

    action: DiagnosticAction
    facts: tuple[tuple[str, FactValue], ...]


@dataclass(frozen=True, slots=True)
class NetworkView:
    """The agent-facing API for observations and requested inspections."""

    observation: NetworkObservation
    inspect: Callable[[DiagnosticAction], InspectionResult]


INSPECTION_FOR_FAULT = MappingProxyType({
    FaultType.VLAN: DiagnosticAction.INSPECT_VLAN,
    FaultType.TRUNK: DiagnosticAction.INSPECT_TRUNK,
    FaultType.GATEWAY: DiagnosticAction.INSPECT_GATEWAY,
    FaultType.ACL: DiagnosticAction.INSPECT_ACL,
    FaultType.DHCP: DiagnosticAction.INSPECT_DHCP,
    FaultType.DNS: DiagnosticAction.INSPECT_DNS,
})

# Candidate knowledge is shared across agents and has no decision order.
PLAUSIBLE_FAULTS = MappingProxyType({
    Symptom.SAME_SWITCH_UNREACHABLE: frozenset({FaultType.VLAN}),
    Symptom.CROSS_SWITCH_UNREACHABLE: frozenset({FaultType.TRUNK}),
    Symptom.OFF_SUBNET_UNREACHABLE: frozenset({FaultType.GATEWAY}),
    Symptom.SINGLE_SERVICE_BLOCKED: frozenset({FaultType.ACL}),
    Symptom.ADDRESS_SETUP_STALLED: frozenset({FaultType.DHCP}),
    Symptom.NAME_ACCESS_FAILURE: frozenset({FaultType.DNS}),
    Symptom.LOCAL_SERVICE_UNREACHABLE: frozenset({FaultType.VLAN, FaultType.TRUNK}),
    Symptom.REMOTE_CONNECTIVITY_FAILURE: frozenset({FaultType.GATEWAY, FaultType.ACL}),
    Symptom.APPLICATION_ACCESS_FAILURE: frozenset({FaultType.DHCP, FaultType.DNS}),
})


class EvidenceStatus(StrEnum):
    CONFIRMS = "confirms"
    RULES_OUT = "rules_out"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class DiagnosticEvidence:
    """Interpretation of a requested inspection against a diagnostic hypothesis."""

    hypothesis: FaultType
    status: EvidenceStatus


def interpret_evidence(hypothesis: FaultType, result: InspectionResult) -> DiagnosticEvidence:
    """Apply shared, case-independent evidence predicates to observable facts."""
    if result.action != INSPECTION_FOR_FAULT[hypothesis]:
        return DiagnosticEvidence(hypothesis, EvidenceStatus.INCONCLUSIVE)

    match hypothesis, dict(result.facts):
        case FaultType.VLAN, {"access_vlan": int(configured), "expected_vlan": int(expected)}:
            abnormal = configured != expected
        case FaultType.TRUNK, {"allowed_vlans": tuple(allowed), "required_vlan": int(required)}:
            abnormal = required not in allowed
        case FaultType.GATEWAY, {"configured_gateway": str(configured), "expected_gateway": str(expected)}:
            abnormal = configured != expected
        case FaultType.ACL, {"flow_verdict": "permit" | "deny" as verdict}:
            abnormal = verdict == "deny"
        case FaultType.DHCP, {"lease_probe": "offer" | "no_offer" as outcome}:
            abnormal = outcome == "no_offer"
        case FaultType.DNS, {"resolver_probe": "NOERROR" | "SERVFAIL" as outcome}:
            abnormal = outcome == "SERVFAIL"
        case _:
            return DiagnosticEvidence(hypothesis, EvidenceStatus.INCONCLUSIVE)

    status = EvidenceStatus.CONFIRMS if abnormal else EvidenceStatus.RULES_OUT
    return DiagnosticEvidence(hypothesis, status)
