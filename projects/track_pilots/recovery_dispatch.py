"""Check a proposed retry against the service's current capabilities before dispatch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ServiceObservation:
    lookup_available: bool
    deduplicates: bool
    age_minutes: int
    valid_for_minutes: int

    def __post_init__(self):
        if (
            type(self.lookup_available) is not bool
            or type(self.deduplicates) is not bool
        ):
            raise ValueError("expected Boolean service capabilities")
        if any(
            type(v) is not int or v < 0
            for v in (self.age_minutes, self.valid_for_minutes)
        ):
            raise ValueError("expected nonnegative integer clock measurements")


def authorize(recommendation, observation):
    """The caller supplies fresh service observations for the original request and key."""
    if recommendation not in ("lookup", "retry", "escalate"):
        raise ValueError("unknown recommendation")
    if recommendation != "retry":
        return recommendation
    if observation is None:
        return None
    if observation.lookup_available:
        return "lookup"
    if (
        observation.deduplicates
        and observation.age_minutes < observation.valid_for_minutes
    ):
        return "retry"
    return "escalate"
