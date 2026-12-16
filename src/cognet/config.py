"""Parameters for the selected ACT-R mechanisms."""

from dataclasses import dataclass
from math import isfinite


def _require_finite(name: str, value: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        finite = isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be a finite number")


@dataclass(frozen=True, slots=True)
class ACTRConfig:
    """Project parameters, with latency factor and production time in seconds."""

    decay: float = 0.5
    activation_offset: float = 0.0
    latency_exponent: float = 1.0
    retrieval_threshold: float = -2.0
    latency_factor: float = 0.2
    production_time: float = 0.05

    def __post_init__(self) -> None:
        for name, value in (
            ("decay", self.decay),
            ("latency_exponent", self.latency_exponent),
            ("latency_factor", self.latency_factor),
            ("production_time", self.production_time),
        ):
            _require_finite(name, value)
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        _require_finite("activation_offset", self.activation_offset)
        _require_finite("retrieval_threshold", self.retrieval_threshold)
