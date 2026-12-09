from collections import defaultdict
from random import Random
from statistics import mean, stdev


def compare(baseline: list[list[dict]], candidate: list[list[dict]], *, draws: int = 4000) -> dict:
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("provide matched sets of baseline and candidate ledgers")
    group_differences = defaultdict(list)
    seed_differences = []
    expected_ids = None
    for before, after in zip(baseline, candidate, strict=True):
        left, right = ({row["id"]: row for row in arm} for arm in (before, after))
        if len(left) != len(before) or len(right) != len(after) or left.keys() != right.keys():
            raise ValueError("ledgers require the same unique task IDs")
        if expected_ids is not None and left.keys() != expected_ids:
            raise ValueError("task IDs must match across seeds")
        expected_ids = left.keys()
        differences = []
        for identifier in sorted(left):
            a, b = left[identifier], right[identifier]
            if (a["group"], a["expected_status"]) != (b["group"], b["expected_status"]):
                raise ValueError("inconsistent task metadata")
            if a["expected_status"] != "repair":
                continue
            difference = int(b["success"]) - int(a["success"])
            differences.append(difference)
            group_differences[a["group"]].append(difference)
        if not differences:
            raise ValueError("comparison requires at least one designated repair task")
        seed_differences.append(mean(differences))
    groups = [(sum(values), len(values)) for _, values in sorted(group_differences.items())]
    interval = None
    if len(groups) > 1:
        rng = Random(1661)
        boot = []
        for _ in range(draws):
            sampled = rng.choices(groups, k=len(groups))
            boot.append(sum(total for total, _ in sampled) / sum(size for _, size in sampled))
        boot.sort()
        interval = [boot[int((draws - 1) * p)] for p in (0.025, 0.975)]
    return {
        "repair_difference_by_seed": seed_differences,
        "repair_difference_mean": mean(seed_differences),
        "repair_difference_sd": stdev(seed_differences) if len(seed_differences) > 1 else None,
        "grouped_bootstrap_95pct": interval,
        "groups": len(groups), "repairs_per_seed": sum(n for _, n in groups) // len(baseline),
    }
