"""Frozen evaluator fixtures and their restricted synthetic network views."""

from dataclasses import dataclass, replace

from .network import (
    DiagnosticAction,
    FaultType,
    InspectionResult,
    NetworkContext,
    NetworkObservation,
    NetworkView,
    Symptom,
)

SCENARIO_SET_VERSION = "1"


@dataclass(frozen=True, slots=True)
class _NetworkState:
    access_vlan: int = 20
    allowed_vlans: tuple[int, ...] = (10, 20)
    configured_gateway: str = "192.0.2.1"
    flow_verdict: str = "permit"
    lease_probe: str = "offer"
    resolver_probe: str = "NOERROR"

    def inspect(self, action: DiagnosticAction) -> InspectionResult:
        if not isinstance(action, DiagnosticAction):
            raise ValueError("unsupported diagnostic action")

        match action:
            case DiagnosticAction.INSPECT_VLAN:
                facts = (("access_vlan", self.access_vlan), ("expected_vlan", 20))
            case DiagnosticAction.INSPECT_TRUNK:
                facts = (("allowed_vlans", self.allowed_vlans), ("required_vlan", 20))
            case DiagnosticAction.INSPECT_GATEWAY:
                facts = (
                    ("configured_gateway", self.configured_gateway),
                    ("expected_gateway", "192.0.2.1"),
                )
            case DiagnosticAction.INSPECT_ACL:
                facts = (("flow_verdict", self.flow_verdict),)
            case DiagnosticAction.INSPECT_DHCP:
                facts = (("lease_probe", self.lease_probe),)
            case DiagnosticAction.INSPECT_DNS:
                facts = (("resolver_probe", self.resolver_probe),)

        return InspectionResult(action, facts)


@dataclass(frozen=True, slots=True)
class ScenarioFixture:
    """Evaluator-owned case. Provide only its network view to a diagnosing agent."""

    scenario_id: str
    ground_truth: FaultType
    observation: NetworkObservation
    _state: _NetworkState

    def network_view(self) -> NetworkView:
        state = self._state

        def inspect(action: DiagnosticAction) -> InspectionResult:
            return state.inspect(action)

        return NetworkView(self.observation, inspect)


_HEALTHY = _NetworkState()
_VLAN = replace(_HEALTHY, access_vlan=30)
_TRUNK = replace(_HEALTHY, allowed_vlans=(10,))
_GATEWAY = replace(_HEALTHY, configured_gateway="192.0.2.254")
_ACL = replace(_HEALTHY, flow_verdict="deny")
_DHCP = replace(_HEALTHY, lease_probe="no_offer")
_DNS = replace(_HEALTHY, resolver_probe="SERVFAIL")

_LOCAL = NetworkObservation(Symptom.LOCAL_SERVICE_UNREACHABLE, NetworkContext.SWITCHED_SEGMENT)
_REMOTE = NetworkObservation(Symptom.REMOTE_CONNECTIVITY_FAILURE, NetworkContext.ROUTED_SUBNET)
_APP = NetworkObservation(Symptom.APPLICATION_ACCESS_FAILURE, NetworkContext.CLIENT_ACCESS)

EVALUATION_SCENARIOS: tuple[ScenarioFixture, ...] = (
    ScenarioFixture(
        "D01", FaultType.VLAN,
        NetworkObservation(Symptom.SAME_SWITCH_UNREACHABLE, NetworkContext.SWITCHED_SEGMENT),
        _VLAN,
    ),
    ScenarioFixture(
        "D02", FaultType.TRUNK,
        NetworkObservation(Symptom.CROSS_SWITCH_UNREACHABLE, NetworkContext.SWITCHED_SEGMENT),
        _TRUNK,
    ),
    ScenarioFixture(
        "D03", FaultType.GATEWAY,
        NetworkObservation(Symptom.OFF_SUBNET_UNREACHABLE, NetworkContext.ROUTED_SUBNET),
        _GATEWAY,
    ),
    ScenarioFixture(
        "D04", FaultType.ACL,
        NetworkObservation(Symptom.SINGLE_SERVICE_BLOCKED, NetworkContext.ROUTED_SUBNET),
        _ACL,
    ),
    ScenarioFixture(
        "D05", FaultType.DHCP,
        NetworkObservation(Symptom.ADDRESS_SETUP_STALLED, NetworkContext.CLIENT_ACCESS),
        _DHCP,
    ),
    ScenarioFixture(
        "D06", FaultType.DNS,
        NetworkObservation(Symptom.NAME_ACCESS_FAILURE, NetworkContext.CLIENT_ACCESS),
        _DNS,
    ),
    ScenarioFixture("A01", FaultType.VLAN, _LOCAL, _VLAN),
    ScenarioFixture("A02", FaultType.TRUNK, _LOCAL, _TRUNK),
    ScenarioFixture("A03", FaultType.GATEWAY, _REMOTE, _GATEWAY),
    ScenarioFixture("A04", FaultType.ACL, _REMOTE, _ACL),
    ScenarioFixture("A05", FaultType.DHCP, _APP, _DHCP),
    ScenarioFixture("A06", FaultType.DNS, _APP, _DNS),
)
