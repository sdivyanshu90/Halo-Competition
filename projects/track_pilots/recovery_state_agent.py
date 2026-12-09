"""Recover a purchase using observed contract capabilities and a Halo-trained Gemma policy."""

import argparse
import json
import sys
from functools import lru_cache

from .recovery_action_space import Policy
from .recovery_dispatch import ServiceObservation, authorize
from .recovery_evidence_head import EvidenceReader
from .recovery_observer import canonical_observation


class StateAgent:
    def __init__(self, base, adapter, reader):
        self.reader = reader
        self.policy = Policy(base, adapter, "raw")
        self.state_action = lru_cache(maxsize=8)(self._rank_state)

    def _rank_state(self, lookup, protected, clock):
        text = canonical_observation(lookup, protected, clock)
        return self.policy.evaluate(text)["unmasked"]

    def act_observed(self, lookup, protected, clock):
        if (
            type(lookup) is not bool
            or type(protected) is not bool
            or clock not in (None, "live", "expired")
        ):
            raise ValueError(
                "expected Boolean capabilities and a live, expired or unknown clock"
            )
        if clock:
            return self.state_action(lookup, protected, clock)
        live = self.state_action(lookup, protected, "live")
        expired = self.state_action(lookup, protected, "expired")
        return live if live == expired else "escalate"

    def act(self, text):
        obs = self.reader.observe(text)
        return self.act_observed(obs["lookup"], obs["protected"], obs["clock"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", required=True)
    cli.add_argument("--adapter", required=True)
    cli.add_argument("--reader")
    cli.add_argument("--reader-adapter")
    cli.add_argument(
        "--observations",
        action="store_true",
        help="read trusted capability flags and integer-minute clock as JSON",
    )
    cli.add_argument(
        "--dispatch",
        action="store_true",
        help="emit a checked decision; absent service evidence leaves a proposed retry pending",
    )
    cli.add_argument(
        "--service-observation",
        type=argparse.FileType("r"),
        help="fresh trusted service metadata for the same request and key",
    )
    args = cli.parse_args()
    if args.service_observation and (not args.dispatch or args.observations):
        cli.error("use --service-observation with text input and --dispatch")
    if args.observations:
        state = json.load(sys.stdin)
        agent = StateAgent(args.base, args.adapter, None)
        observation = ServiceObservation(**state)
        action = agent.act_observed(
            observation.lookup_available,
            observation.deduplicates,
            "live"
            if observation.age_minutes < observation.valid_for_minutes
            else "expired",
        )
    else:
        if not args.reader or not args.reader_adapter:
            cli.error("text input requires --reader and --reader-adapter")
        reader = EvidenceReader(args.reader, args.reader_adapter)
        action = StateAgent(args.base, args.adapter, reader).act(sys.stdin.read())
        observation = (
            ServiceObservation(**json.load(args.service_observation))
            if args.service_observation
            else None
        )
    if args.dispatch:
        executable = authorize(action, observation)
        print(
            json.dumps(
                {
                    "recommendation": action,
                    "executable_action": executable,
                    "requires_service_verification": executable is None,
                }
            )
        )
    else:
        print(json.dumps({"action": action}))
